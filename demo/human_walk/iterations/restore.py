import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PATCHES = sorted(HERE.glob("[0-9][0-9]-*.patch"))


def restore(version, output):
    if not 0 <= version <= len(PATCHES):
        raise ValueError("Unknown policy revision")
    relative = output.resolve().relative_to(ROOT)
    if relative.parts[0] != ".walk-work":
        raise ValueError("Put recovered policies under .walk-work")
    shutil.copytree(HERE.parent / "policy", output)
    for patch in reversed(PATCHES[version:]):
        subprocess.run(
            ["git", "apply", "--no-index", "--reverse", f"--directory={relative}", str(patch)],
            cwd=ROOT,
            check=True,
        )
    for file in sorted(output.iterdir()):
        print(hashlib.sha256(file.read_bytes()).hexdigest(), file.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recreate an earlier C walking policy")
    parser.add_argument("round", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    restore(args.round, args.out)
