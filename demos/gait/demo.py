import argparse
import os
import shutil
import subprocess
import time
import tomllib
from pathlib import Path

from terrain import add_arguments, from_args

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = Path(os.getenv("WALK_WORK", ROOT / ".walk-work")).resolve()
CONFIG = tomllib.loads((HERE / "experiment.toml").read_text())


def run(*command, cwd=ROOT):
    subprocess.run(command, cwd=cwd, check=True)


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        TMPDIR=str(WORK),
        UV_CACHE_DIR=str(WORK / "cache"),
        npm_config_cache=str(WORK / "cache/npm"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    if WORK.parent == ROOT and WORK.name == ".walk-work":
        name = subprocess.check_output(
            ["git", "rev-parse", "--git-path", "info/exclude"], cwd=ROOT, text=True
        ).strip()
        exclude = ROOT / name
        if not exclude.exists() or "/.walk-work/" not in exclude.read_text().splitlines():
            exclude.parent.mkdir(exist_ok=True, parents=True)
            with exclude.open("a") as rules:
                rules.write("\n/.walk-work/\n")
    for tool in ("git", "uv", "cmake", "ninja", "dtc", "cc", "pkg-config"):
        if not shutil.which(tool):
            raise SystemExit(f"Missing build tool {tool}")
    python = WORK / "venv/bin/python"
    if not python.exists():
        run("uv", "venv", "--python", "3.12", python.parents[1])
    run("uv", "pip", "install", "--python", python, "-r", HERE / "requirements.txt")
    os.environ["PATH"] = str(python.parent) + os.pathsep + os.environ["PATH"]
    zephyr = CONFIG["zephyr"]
    workspace = WORK / "zephyr-ws"
    source = Path(os.getenv("ZEPHYR_BASE", workspace / "zephyr")).resolve()
    if not source.exists() and "ZEPHYR_BASE" not in os.environ:
        run("git", "clone", "--depth=1", "--branch", zephyr["revision"], zephyr["repo"], source)
    actual = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source, text=True
    ).strip()
    if actual != zephyr["commit"]:
        raise SystemExit(
            f"Expected Zephyr {zephyr['revision']}. Unset ZEPHYR_BASE for a local checkout."
        )
    if source == workspace / "zephyr" and not (workspace / ".west/config").is_file():
        (workspace / ".west").mkdir(exist_ok=True)
        for key, value in (
            ("manifest.path", "zephyr"),
            ("manifest.file", "west.yml"),
            ("zephyr.base", "zephyr"),
        ):
            run("west", "config", "--local", key, value, cwd=workspace)
    os.environ["ZEPHYR_BASE"] = str(source)
    return python


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build, execute and replay the AX650 gait demo"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    add_arguments(parser)
    args = parser.parse_args()
    terrain = from_args(args)
    python = prepare()
    options = [] if "WALK_QEMU" in os.environ else ["--with-qemu"]
    run(python, HERE / "build.py", *options)
    if not args.build_only:
        out = args.out.resolve() if args.out else WORK / "runs" / f"ax650-{time.time_ns()}"
        course = (
            []
            if terrain.kind == "flat"
            else [
                "--terrain",
                terrain.kind,
                "--slope-deg",
                str(terrain.slope_deg),
                "--start-m",
                str(terrain.start_m),
            ]
        )
        run(python, HERE / "run.py", "--seed", str(args.seed), "--out", out, *course)
        run(python, HERE / "verify.py", out)
        if not args.no_video:
            run(python, HERE / "render.py", out, "--output", out / "gait.mp4")
            run(python, HERE / "render.py", out, "--output", out / "gait.html")
            print(out / "gait.html")
        print(out / "result.json")
