import argparse
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

from west.configuration import ConfigFile, Configuration
from west.manifest import Manifest

HERE = Path(__file__).resolve().parent
WORK = Path(os.getenv("WALK_WORK", HERE.parents[1] / ".walk-work")).resolve()
MANIFEST = Manifest.from_data((HERE / "west.yml").read_text())
PROJECTS = {p.name: p for p in MANIFEST.projects[1:]}


def path(name):
    return WORK / PROJECTS[name].path


def check(name, directory=None):
    directory = directory or path(name)
    if not (directory / ".git").exists():
        raise ValueError(f"Missing {name} in {directory}. Run demo.py --setup")
    actual = subprocess.check_output(
        ["git", "-C", directory, "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != PROJECTS[name].revision:
        raise ValueError(f"Unexpected {name} revision in {directory}. Run west update {name}")
    return directory


def register():
    WORK.mkdir(parents=True, exist_ok=True)
    link = WORK / "gait"
    if not link.exists():
        link.symlink_to(HERE, target_is_directory=True)
    if not link.samefile(HERE):
        raise ValueError(f"{WORK} is already registered to another Gait checkout")
    (WORK / ".west").mkdir(exist_ok=True)
    config = WORK / ".west/config"
    if not config.exists():
        config.touch()
    cfg = Configuration(topdir=str(WORK))
    for name, value in (
        ("manifest.path", "gait"),
        ("manifest.file", "west.yml"),
        ("zephyr.base", PROJECTS["zephyr"].path),
    ):
        current = cfg.get(name, configfile=ConfigFile.LOCAL)
        if current and current != value:
            raise ValueError(f"Use a dedicated WALK_WORK directory. Found {name}={current}")
        cfg.set(name, value, configfile=ConfigFile.LOCAL)


def populate(cache, project, source):
    repo = cache / project.name
    subprocess.run(
        ["git", "init", "-q", "--bare", "-b", "main", "--template=", repo], check=True
    )
    subprocess.run(
        [
            "git",
            "-C",
            repo,
            "fetch",
            "--no-write-fetch-head",
            "--no-tags",
            "--depth=1",
            source,
            f"{project.revision}:refs/heads/main",
        ],
        check=True,
    )


def sync(archive=None):
    register()
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        cache = Path(tmp)
        if archive:
            with tarfile.open(archive) as package:
                package.extractall(cache, filter="data")
            frozen = Manifest.from_data((cache / "west.yml").read_text())
            if {p.name: p.revision for p in frozen.projects[1:]} != {
                name: p.revision for name, p in PROJECTS.items()
            }:
                raise ValueError("Archive revisions differ from west.yml")
        env = dict(os.environ)
        for name, project in PROJECTS.items():
            directory = path(name)
            if directory.is_symlink():
                check(name)
            elif not directory.exists() and not archive:
                # Limit the first download to the exact commit, including older revisions.
                populate(cache, project, project.url)
        if archive:
            env["GIT_ALLOW_PROTOCOL"] = "file"
        names = [name for name in PROJECTS if not path(name).is_symlink()]
        subprocess.run(
            ["west", "update", "-k", "--name-cache", cache, *names],
            cwd=WORK,
            env=env,
            check=True,
        )
    for name in PROJECTS:
        check(name)


def pack(archive):
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        cache = Path(tmp)
        subprocess.run(
            ["west", "manifest", "--freeze", "-o", cache / "west.yml"], cwd=WORK, check=True
        )
        for name, project in PROJECTS.items():
            populate(cache, project, check(name))
        with tarfile.open(archive, "x:gz", compresslevel=1) as output:
            for item in sorted(cache.iterdir()):
                output.add(item, arcname=item.name)
    print(archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the Gait west workspace")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--sources", type=Path)
    action.add_argument("--pack", type=Path)
    args = parser.parse_args()
    if args.pack:
        pack(args.pack.resolve())
    else:
        sync(args.sources)
