import os
import subprocess
from pathlib import Path

from west.commands import WestCommand


class Gait(WestCommand):
    def __init__(self):
        super().__init__(
            "gait",
            "Watch the robot in MuJoCo",
            "Build the Gait firmware and run a live AX650 simulation.",
        )

    def do_add_parser(self, parser_adder):
        parser = parser_adder.add_parser(
            self.name, help=self.help, description=self.description
        )
        parser.add_argument(
            "--gait", choices=("walk", "run", "auto", "jump", "step", "roll", "circuit")
        )
        parser.add_argument(
            "--terrain",
            choices=(
                "flat",
                "uphill",
                "downhill",
                "hill",
                "valley",
                "track",
                "trail",
                "field",
                "indoor",
                "outdoor",
                "mountain",
                "journey",
            ),
        )
        parser.add_argument("--seed", type=int, default=104)
        parser.add_argument("--camera-hz", type=int, choices=(25, 50), default=50)
        parser.add_argument("--camera", choices=("assist", "monitor", "off"), default="assist")
        parser.add_argument("--out", type=Path)
        parser.add_argument("--build-only", action="store_true")
        parser.add_argument("--no-window", action="store_true")
        parser.add_argument(
            "--snapshot-at", type=float, help="Save a window frame at this simulated second"
        )
        parser.add_argument(
            "--pack-sources", type=Path, help="Export the pinned sources for offline use"
        )
        parser.add_argument(
            "--once", action="store_true", help="Close the window at the finish"
        )
        return parser

    def do_run(self, args, unknown_args):
        work = Path(self.topdir)
        demo = Path(__file__).resolve().parent
        python = work / "venv/bin/python"
        if not python.is_file():
            self.die(f"Run python3.12 {demo}/demo.py --setup first")
        env = {
            **os.environ,
            "WALK_WORK": str(work),
            "TMPDIR": str(work),
            "ZEPHYR_BASE": self.manifest.get_projects(["zephyr"])[0].abspath,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PATH": f"{python.parent}{os.pathsep}{os.environ['PATH']}",
        }

        def launch(command):
            subprocess.run([str(part) for part in command], env=env, cwd=work, check=True)

        if args.pack_sources:
            launch([python, demo / "workspace.py", "--pack", args.pack_sources.resolve()])
            return
        build = [python, demo / "build.py"]
        if not args.build_only:
            build.append("--reuse")
        if not env.get("WALK_QEMU"):
            build.append("--with-qemu")
        launch(build)
        if not args.build_only:
            defaults = {
                "auto": "journey",
                "circuit": "journey",
                "jump": "flat",
                "step": "flat",
                "roll": "flat",
            }
            terrain = args.terrain or defaults.get(args.gait, "field")
            auto = terrain in ("indoor", "outdoor", "mountain", "journey")
            command = [
                python,
                demo / "watch.py",
                "--gait",
                args.gait or ("auto" if auto else "walk"),
                "--terrain",
                terrain,
                "--seed",
                str(args.seed),
                "--camera-hz",
                str(args.camera_hz),
                "--camera",
                args.camera,
            ]
            if args.out:
                command.extend(["--out", args.out.resolve()])
            if args.snapshot_at is not None:
                command.extend(["--snapshot-at", str(args.snapshot_at)])
            if args.no_window:
                command.append("--no-window")
            if args.once:
                command.append("--once")
            launch(command)
