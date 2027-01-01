import argparse
import csv
import ctypes as ct
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import mujoco as mj
import numpy as np

from simulation.robot import JOINTS, REVISION, fetch, make_scene
from workspace import PROJECTS, check

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = Path(os.getenv("WALK_WORK", ROOT / ".walk-work")).resolve()
CONFIG = tomllib.loads((HERE / "experiment.toml").read_text())
MOTIONS = ("walk", "run", "track_walk", "track_run", "auto", "jump", "step", "roll", "circuit")
FIXED = MOTIONS[:4]


def reference_path(mode):
    return WORK / ("reference.bin" if mode == "walk" else mode + ".bin")


@dataclass
class Motion:
    frames: int
    home: np.ndarray
    recorded: np.ndarray | None = None

    def __len__(self):
        return self.frames


def motion(mode, manifest=None):
    manifest = manifest or json.loads((WORK / "build.json").read_text())
    if manifest.get("planner"):
        lib = ct.CDLL(str(WORK / "control.so"))
        lib.hw_state_size.restype = ct.c_size_t
        lib.hw_initial.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_void_p]
        lib.hw_initial.restype = ct.c_uint32
        state = ct.create_string_buffer(lib.hw_state_size())
        neutral = np.empty(70, "<f4")
        n = lib.hw_initial(state, MOTIONS.index(mode), neutral.ctypes.data)
        if n < 1 or not np.isfinite(neutral).all():
            raise ValueError("Invalid initial stance")
        return Motion(n, neutral)
    path = reference_path(mode)
    if path.name not in manifest["sources"] or digest(path) != manifest["sources"][path.name]:
        raise ValueError("Motion reference mismatch")
    recorded = np.fromfile(path, "<f4").reshape(-1, 70)
    return Motion(len(recorded), recorded[0], recorded)


def make_knots(source_path, stages, target):
    with source_path.open(encoding="ascii", newline="") as source:
        rows = csv.reader(source)
        next(rows)
        knots = []
        for stage, count in stages.items():
            for index in range(count):
                name, number, *values = next(rows)
                if name != stage or int(number) != index or len(values) != 32:
                    raise ValueError(f"Expected {stage} knot {index}")
                knots.append(values)
        if next(rows, None) is not None:
            raise ValueError("Unexpected rows after the stopping trajectory")
    points = np.array(knots, dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite gait knot")
    points.tofile(target)


def make_walk(cc, policy):
    stages = {"level": 25, "uphill": 25, "downhill": 25, "start": 40, "stop": 40}
    make_knots(policy / "stride.csv", stages, WORK / "knots.bin")
    run(*cc, policy / "stride.c", "-lm", "-o", WORK / "stride")
    run(
        WORK / "stride",
        WORK / "knots.bin",
        reference_path("walk"),
        reference_path("track_walk"),
        WORK / "grades.bin",
    )


def make_references(xml, mjdir, has_stride):
    reference = reference_path("walk")
    if not hasattr(ct.CDLL(str(WORK / "control.so")), "hw_set_mode"):
        run(WORK / "preview", xml, reference, DYLD_LIBRARY_PATH=str(mjdir))
        return reference, [reference]
    paths = [reference_path(mode) for mode in FIXED]

    def generate(i):
        if has_stride and FIXED[i].endswith("walk"):
            return
        run(WORK / "preview", xml, paths[i], str(i), DYLD_LIBRARY_PATH=str(mjdir))

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(generate, range(len(paths))))
    combined = WORK / "motions.bin"
    with combined.open("wb") as stream:
        for path in paths:
            stream.write(path.read_bytes())
    return combined, paths


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def runner_sources():
    scripts = [
        *HERE.glob("*.py"),
        *HERE.glob("communication/*.py"),
        *HERE.glob("simulation/*.py"),
    ]
    return {str(path.relative_to(HERE)): digest(path) for path in sorted(scripts)}


def can_reuse(policy, zephyr, with_qemu):
    try:
        manifest = json.loads((WORK / "build.json").read_text())
        files = [(WORK / "firmware/zephyr/zephyr.elf", manifest["elf"])]
        files.extend((WORK / name, sha) for name, sha in manifest["binaries"].items())
        files.extend((HERE / name, sha) for name, sha in manifest["firmware_sources"].items())
        files.extend((ROOT / name, sha) for name, sha in manifest["platform_sources"].items())
        files.extend((HERE / name, sha) for name, sha in manifest["generator"].items())
        for name, sha in manifest["sources"].items():
            files.append(
                ((WORK if name.endswith(".bin") or name == "inertia.h" else policy) / name, sha)
            )
        if with_qemu:
            check("qemu")
            files.append((WORK / "build-qemu/qemu-system-aarch64", manifest["qemu_binary"]))
        return (
            manifest["zephyr"] == PROJECTS["zephyr"].revision
            and manifest["mujoco"] == mj.__version__
            and manifest["experiment"] == digest(HERE / "experiment.toml")
            and manifest["qemu_patch"] == digest(HERE / CONFIG["qemu"]["patch"])
            and manifest["camera_patch"] == digest(HERE / CONFIG["qemu"]["camera_patch"])
            and policy == HERE / "policy"
            and zephyr is not None
            and all(digest(file) == fingerprint for file, fingerprint in files)
        )
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return False


def run(*command, cwd=None, **extra):
    subprocess.run(
        command, cwd=cwd, check=True, env={**os.environ, "TMPDIR": str(WORK), **extra}
    )


def build_qemu():
    spec = CONFIG["qemu"]
    upstream = check("qemu")
    if PROJECTS["qemu"].revision != spec["revision"]:
        raise ValueError("The QEMU source differs from the experiment protocol")
    source = WORK / "src/qemu"
    target = WORK / "build-qemu"
    target.mkdir(exist_ok=True)
    if not source.exists():
        run("git", "init", "-q", source)
        run("git", "fetch", "--no-tags", "--depth=1", upstream, spec["revision"], cwd=source)
        run("git", "checkout", "--detach", "FETCH_HEAD", cwd=source)
    if (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
        != spec["revision"]
    ):
        raise RuntimeError("Unexpected QEMU revision in " + str(source))
    patches = [HERE / spec[key] for key in ("patch", "camera_patch")]
    # The second patch extends the same machine initialization as the first.
    for applied in range(len(patches), 0, -1):
        if not subprocess.run(
            ["git", "apply", "--reverse", "--check", patches[applied - 1]],
            cwd=source,
            check=False,
            stderr=subprocess.DEVNULL,
        ).returncode:
            break
    else:
        applied = 0
    for patch in patches[applied:]:
        run("git", "apply", "--check", patch, cwd=source)
        run("git", "apply", patch, cwd=source)
    if not (target / "build.ninja").exists():
        for name in ("dtc", "keycodemapdb", "berkeley-softfloat-3", "berkeley-testfloat-3"):
            dependency = check(name)
            staged = source / "subprojects" / name
            if not staged.exists():
                shutil.copytree(dependency, staged, ignore=shutil.ignore_patterns(".git"))
                overlay = source / "subprojects/packagefiles" / name
                if overlay.is_dir():
                    shutil.copytree(overlay, staged, dirs_exist_ok=True)
        run(
            source / "configure",
            "--disable-download",
            "--enable-fdt=internal",
            *spec["configure"],
            cwd=target,
        )
    run("ninja", "-j", str(min(os.cpu_count() or 1, 8)), "qemu-system-aarch64", cwd=target)


def build(policy, zephyr, with_qemu, native_only, reuse=False):
    started = time.monotonic()
    stamp = datetime.now(UTC).isoformat()
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(WORK)
    if zephyr:
        check("zephyr", zephyr)
    if PROJECTS["zephyr"].revision != CONFIG["zephyr"]["commit"]:
        raise ValueError("The Zephyr source differs from the experiment protocol")
    headers = check("mujoco") / "include"
    if mj.__version__ != PROJECTS["mujoco"].userdata["version"]:
        raise ValueError("The MuJoCo runtime differs from west.yml")
    sdk = Path.home() / ".tools" / ("zephyr-sdk-" + CONFIG["zephyr"]["sdk"])
    if sdk.is_dir():
        os.environ.setdefault("ZEPHYR_SDK_INSTALL_DIR", str(sdk))
    if reuse and not native_only and can_reuse(policy, zephyr, with_qemu):
        print("Using the existing AX650 firmware", flush=True)
        return
    if with_qemu:
        build_qemu()
    assets = fetch(WORK / "src/berkeley")
    xml = WORK / "physics.xml"
    xml.write_text(make_scene(assets, visual=False, camera=(policy / "vision.c").exists()))
    model = mj.MjModel.from_xml_path(str(xml))
    if tuple(model.joint(i + 1).name for i in range(22)) != JOINTS[12:] + JOINTS[:12]:
        raise ValueError("The joint order is inconsistent with the C planner")
    if tuple(model.actuator(i).name for i in range(22)) != JOINTS[12:] + JOINTS[:12]:
        raise ValueError("The actuator order is inconsistent with the C planner")
    mjdir = Path(mj.__file__).resolve().parent
    library = next(
        mjdir.glob("libmujoco.*.dylib" if sys.platform == "darwin" else "libmujoco.so.*")
    )
    cc = [
        os.getenv("CC", "cc"),
        "-O3",
        "-ffp-contract=off",
        "-std=c17",
        "-Wall",
        "-Wextra",
        "-I",
        str(policy),
        "-I",
        str(ROOT / "src/drivers/ax650x"),
    ]
    online = (policy / "engine.c").is_file()
    if online:
        from design.inertia import generate

        generate(xml, WORK / "inertia.h")
    else:
        run(
            *cc,
            "-I",
            headers,
            policy / "preview.c",
            library,
            "-lm",
            f"-Wl,-rpath,{mjdir}",
            "-o",
            WORK / "preview",
        )
    shared = cc + ["-shared", "-fPIC"]
    vision = [policy / "vision.c"] if (policy / "vision.c").exists() else []
    navigation = [policy / "navigation.c"] if (policy / "navigation.c").exists() else []
    has_stride = (policy / "stride.c").is_file()
    grade_inputs = []
    planning = (
        ["engine.c", "body.c", "foothold.c", "maneuver.c", "athletics.c"] if online else []
    )
    if online:
        grade_inputs = ["-I", WORK, *[policy / name for name in planning]]
    if has_stride:
        make_walk(cc, policy)
        grade_inputs = [f'-DWALK_GRADES="{WORK / "grades.bin"}"', HERE / "firmware/grades.S"]
    run(
        *shared,
        policy / "control.c",
        *vision,
        *navigation,
        *grade_inputs,
        "-lm",
        "-o",
        WORK / "control.so",
    )
    if online:
        reference, paths = WORK / "inertia.h", []
    else:
        reference, paths = make_references(xml, mjdir, has_stride)
    if navigation and not online:
        library_path = reference_path("auto")
        with library_path.open("wb") as stream:
            for name in ("track_walk", "track_run"):
                stream.write(reference_path(name).read_bytes())
        paths.append(library_path)
        actions = WORK / "actions"
        run(*cc, policy / "actions.c", "-lm", "-o", actions)
        run(actions, reference_path("run"), reference_path("jump"), reference_path("roll"))
        make_knots(policy / "hurdle.csv", {"step": 77}, WORK / "hurdle.bin")
        run(WORK / "stride", "step", WORK / "hurdle.bin", reference_path("step"))
        paths.extend(reference_path(name) for name in ("jump", "step", "roll"))
        circuit = reference_path("circuit")
        with circuit.open("wb") as stream:
            for name in ("step", "auto", "jump", "roll"):
                stream.write(reference_path(name).read_bytes())
        paths.append(circuit)
        with reference.open("wb") as stream:
            for name in ("walk", "run", "circuit"):
                stream.write(reference_path(name).read_bytes())
    run(
        *shared,
        HERE / "communication/transport.c",
        HERE / "communication/frames.c",
        "-lm",
        "-o",
        WORK / "transport.so",
    )
    run(
        *shared,
        "-I",
        HERE / "communication",
        "-I",
        HERE / "electrical",
        policy / "servo.c",
        HERE / "electrical/drive.c",
        HERE / "communication/network.c",
        HERE / "communication/frames.c",
        "-lm",
        "-o",
        WORK / "plant.so",
    )
    inputs = {name: digest(policy / name) for name in ("walk.h", "control.c", "servo.c")}
    if online:
        inputs.update(
            {name: digest(policy / name) for name in [*planning, "body.h", "engine.h"]}
        )
        inputs["inertia.h"] = digest(WORK / "inertia.h")
    else:
        inputs["preview.c"] = digest(policy / "preview.c")
    if vision:
        inputs.update({name: digest(policy / name) for name in ("vision.c", "vision.h")})
    if navigation:
        inputs["navigation.c"] = digest(policy / "navigation.c")
    if navigation and not online:
        inputs["actions.c"] = digest(policy / "actions.c")
        inputs["hurdle.csv"] = digest(policy / "hurdle.csv")
    if has_stride:
        inputs.update({name: digest(policy / name) for name in ("stride.c", "stride.csv")})
        inputs["grades.bin"] = digest(WORK / "grades.bin")
    inputs.update({path.name: digest(path) for path in paths})
    policy_id = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    lib = ct.CDLL(str(WORK / "control.so"))
    compass = []
    if hasattr(lib, "hw_use_compass"):
        lib.hw_use_compass.argtypes = [ct.c_uint32]
        lib.hw_use_compass.restype = ct.c_int
        compass = [name for i, name in enumerate(MOTIONS) if lib.hw_use_compass(i)]
    manifest = {
        "policy_id": policy_id,
        "range_enabled": online or len(paths) > 1,
        "planner": online,
        "compass_modes": compass,
        "sources": inputs,
        "model": REVISION,
        "mujoco": mj.__version__,
        "west_projects": {name: project.revision for name, project in PROJECTS.items()},
        "generator": {
            name: digest(HERE / name)
            for name in (
                "build.py",
                "design/inertia.py",
                "workspace.py",
                "simulation/robot.py",
                "simulation/terrain.py",
            )
        },
        "started_utc": stamp,
        "experiment": digest(HERE / "experiment.toml"),
        "qemu_patch": digest(HERE / CONFIG["qemu"]["patch"]),
        "camera_patch": digest(HERE / CONFIG["qemu"]["camera_patch"]),
        "firmware_sources": {
            str(path.relative_to(HERE)): digest(path)
            for path in sorted(
                [
                    *HERE.glob("app/*.[ch]"),
                    *HERE.glob("communication/*.[ch]"),
                    *HERE.glob("firmware/*.[ch]"),
                    *HERE.glob("electrical/*.[ch]"),
                    *HERE.glob("firmware/*.S"),
                    HERE / "prj.conf",
                    HERE / "CMakeLists.txt",
                    HERE / "west.yml",
                ]
            )
        },
        "platform_sources": {
            str(path.relative_to(ROOT)): digest(path)
            for path in sorted(
                [
                    *ROOT.glob("src/drivers/ax650x/*.[ch]"),
                    *ROOT.glob("boards/shields/ax650x_sim/**/*"),
                    *ROOT.glob("dts/bindings/*/zllm,ax650x-*.yaml"),
                    ROOT / "dts/bindings/vendor-prefixes.txt",
                    ROOT / "src/drivers/CMakeLists.txt",
                    ROOT / "src/drivers/Kconfig",
                    ROOT / "zephyr/module.yml",
                    ROOT / "src/shell/shell_root.c",
                    ROOT / "src/runtime/zllm_tlog.c",
                    ROOT / "src/runtime/zllm_tlog.h",
                    *ROOT.glob("boards/m5stack/m5stack_ai_pyramid/*"),
                    ROOT / "dts/arm64/axera/ax8850.dtsi",
                ]
            )
            if path.is_file()
        },
        "drive": digest(HERE / "electrical/drive.c"),
        "bus": digest(HERE / "communication/network.c"),
        "codec": digest(HERE / "communication/frames.c"),
        "physics": digest(xml),
        "binaries": {
            lib: digest(WORK / lib) for lib in ("transport.so", "plant.so", "control.so")
        },
    }
    if with_qemu:
        manifest["qemu_binary"] = digest(WORK / "build-qemu/qemu-system-aarch64")
    if not native_only:
        if not zephyr or not (zephyr / "Kconfig").is_file():
            raise SystemExit("Specify --zephyr-base or set ZEPHYR_BASE to a Zephyr checkout")
        firmware = WORK / "firmware"
        run(
            "west",
            "build",
            "--pristine=auto",
            "-b",
            CONFIG["zephyr"]["board"],
            "--shield",
            "ax650x_sim",
            "-s",
            HERE,
            "-d",
            firmware,
            "--",
            f"-DWALK_REFERENCE={reference}",
            f"-DWALK_POLICY_ID={policy_id}",
            f"-DWALK_POLICY_DIR={policy}",
            cwd=WORK if (WORK / ".west/config").exists() else zephyr,
            ZEPHYR_BASE=str(zephyr),
        )
        manifest["zephyr"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=zephyr, text=True
        ).strip()
        manifest["elf"] = digest(firmware / "zephyr/zephyr.elf")
        manifest["kconfig"] = digest(firmware / "zephyr/.config")
        manifest["devicetree"] = digest(firmware / "zephyr/zephyr.dts")
    manifest["build_wall_s"] = time.monotonic() - started
    (WORK / "build.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the zLLM gait demo")
    parser.add_argument(
        "--zephyr-base",
        type=Path,
        default=os.getenv("ZEPHYR_BASE", WORK / PROJECTS["zephyr"].path),
    )
    parser.add_argument("--policy", type=Path, default=HERE / "policy")
    parser.add_argument("--with-qemu", action="store_true")
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    build(
        args.policy.resolve(),
        args.zephyr_base.resolve() if args.zephyr_base else None,
        args.with_qemu,
        args.native_only,
        args.reuse,
    )
