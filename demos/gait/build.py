import argparse
import ctypes as ct
import hashlib
import json
import os
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import mujoco as mj

from robot import JOINTS, REVISION, fetch, make_scene

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = Path(os.getenv("WALK_WORK", ROOT / ".walk-work")).resolve()
CONFIG = tomllib.loads((HERE / "experiment.toml").read_text())
MOTIONS = ("walk", "run", "track_walk", "track_run")


def reference_path(mode):
    return WORK / ("reference.bin" if mode == "walk" else mode + ".bin")


def make_references(xml, mjdir):
    reference = reference_path("walk")
    if not hasattr(ct.CDLL(str(WORK / "control.so")), "hw_set_mode"):
        run(WORK / "preview", xml, reference, DYLD_LIBRARY_PATH=str(mjdir))
        return reference, [reference]
    paths = [reference_path(mode) for mode in MOTIONS]

    def generate(i):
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


def run(*command, cwd=None, **extra):
    subprocess.run(
        command, cwd=cwd, check=True, env={**os.environ, "TMPDIR": str(WORK), **extra}
    )


def build_qemu():
    spec = CONFIG["qemu"]
    source = WORK / "src/qemu"
    target = WORK / "build-qemu"
    target.mkdir(exist_ok=True)
    if not source.exists():
        run("git", "init", "-q", source)
        run("git", "fetch", "--depth=1", spec["repo"], spec["revision"], cwd=source)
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
        run(source / "configure", *spec["configure"], cwd=target)
    run("ninja", "-j", str(min(os.cpu_count() or 1, 8)), "qemu-system-aarch64", cwd=target)


def build(policy, zephyr, with_qemu, native_only):
    started = time.monotonic()
    stamp = datetime.now(UTC).isoformat()
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(WORK)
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
    ]
    run(
        *cc,
        "-I",
        mjdir / "include",
        policy / "preview.c",
        library,
        "-lm",
        f"-Wl,-rpath,{mjdir}",
        "-o",
        WORK / "preview",
    )
    shared = cc + ["-shared", "-fPIC"]
    vision = [policy / "vision.c"] if (policy / "vision.c").exists() else []
    run(*shared, policy / "control.c", *vision, "-lm", "-o", WORK / "control.so")
    reference, paths = make_references(xml, mjdir)
    run(
        *shared,
        HERE / "src/transport.c",
        HERE / "src/frames.c",
        "-lm",
        "-o",
        WORK / "transport.so",
    )
    run(
        *shared,
        "-I",
        HERE / "src",
        policy / "servo.c",
        HERE / "drive/drive.c",
        HERE / "drive/network.c",
        HERE / "src/frames.c",
        "-lm",
        "-o",
        WORK / "plant.so",
    )
    inputs = {
        name: digest(policy / name) for name in ("preview.c", "walk.h", "control.c", "servo.c")
    }
    if vision:
        inputs.update({name: digest(policy / name) for name in ("vision.c", "vision.h")})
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
        "range_enabled": len(paths) > 1,
        "compass_modes": compass,
        "sources": inputs,
        "model": REVISION,
        "mujoco": mj.__version__,
        "started_utc": stamp,
        "experiment": digest(HERE / "experiment.toml"),
        "qemu_patch": digest(HERE / CONFIG["qemu"]["patch"]),
        "camera_patch": digest(HERE / CONFIG["qemu"]["camera_patch"]),
        "firmware_sources": {
            str(path.relative_to(HERE)): digest(path)
            for path in sorted(
                [
                    *HERE.glob("src/*.[ch]"),
                    *HERE.glob("dts/bindings/**/*.yaml"),
                    HERE / "dts/bindings/vendor-prefixes.txt",
                    HERE / "src/reference.S",
                    HERE / "app.overlay",
                    HERE / "prj.conf",
                    HERE / "CMakeLists.txt",
                ]
            )
        },
        "drive": digest(HERE / "drive/drive.c"),
        "bus": digest(HERE / "drive/network.c"),
        "codec": digest(HERE / "src/frames.c"),
        "physics": digest(xml),
        "binaries": {
            lib: digest(WORK / lib) for lib in ("transport.so", "plant.so", "control.so")
        },
    }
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
            "-s",
            HERE,
            "-d",
            firmware,
            "--",
            f"-DWALK_REFERENCE={reference}",
            f"-DWALK_POLICY_ID={policy_id}",
            f"-DWALK_POLICY_DIR={policy}",
            cwd=zephyr,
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
    parser.add_argument("--zephyr-base", type=Path, default=os.getenv("ZEPHYR_BASE"))
    parser.add_argument("--policy", type=Path, default=HERE / "policy")
    parser.add_argument("--with-qemu", action="store_true")
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    build(
        args.policy.resolve(),
        args.zephyr_base.resolve() if args.zephyr_base else None,
        args.with_qemu,
        args.native_only,
    )
