# SPDX-License-Identifier: Apache-2.0

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

EXTENT_RE = re.compile(
    r"^\s*\d+:\s+(\d+)\.\.\s*(\d+):\s+(\d+)\.\.\s*(\d+):\s+(\d+):"
)
BLOCKSIZE_RE = re.compile(r"blocks of (\d+) bytes")


def parse_filefrag(text: str):
    block_size = 4096
    m_bs = BLOCKSIZE_RE.search(text)
    if m_bs:
        block_size = int(m_bs.group(1))
    if block_size % 512 != 0:
        raise ValueError(f"Unsupported filesystem block size: {block_size}")

    extents = []
    for line in text.splitlines():
        m = EXTENT_RE.match(line)
        if not m:
            continue
        log_start = int(m.group(1))
        phys_start = int(m.group(3))
        length = int(m.group(5))
        extents.append((log_start, phys_start, length))
    if not extents:
        raise ValueError("No extents parsed from filefrag -v output")
    return block_size, extents


def build_uboot_script(
    extents,
    block_size: int,
    part_start_sector: int,
    dest_addr: int,
    mmc_dev: int,
) -> str:
    sectors_per_block = block_size // 512
    lines = [f"mmc dev {mmc_dev}"]
    for log_blk, phys_blk, length in extents:
        dst = dest_addr + log_blk * block_size
        lba = part_start_sector + phys_blk * sectors_per_block
        cnt = length * sectors_per_block
        lines.append(f"mmc read 0x{dst:x} 0x{lba:x} 0x{cnt:x}")
    lines.append("echo MODEL_LOAD_DONE")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate a U-Boot mmc read script from Linux 'filefrag -v' output "
            "for eMMC layouts without GPT/MBR partition tables."
        )
    )
    parser.add_argument(
        "filefrag_input",
        help="Path to file containing 'filefrag -v <model>' output, or '-' for stdin",
    )
    parser.add_argument(
        "--part-start",
        type=lambda s: int(s, 0),
        required=True,
        help="Partition start sector (from /sys/block/mmcblk0/<part>/start)",
    )
    parser.add_argument(
        "--dest-addr",
        type=lambda s: int(s, 0),
        default=0x200000000,
        help="Target DRAM physical address (default: 0x200000000)",
    )
    parser.add_argument(
        "--mmc-dev",
        type=int,
        default=0,
        help="U-Boot MMC device index (default: 0)",
    )
    parser.add_argument(
        "--out-txt",
        required=True,
        help="Output path for plain U-Boot command script (.txt)",
    )
    parser.add_argument(
        "--out-scr",
        help="Optional output path for mkimage-wrapped U-Boot script (.scr)",
    )
    args = parser.parse_args()

    if args.filefrag_input == "-":
        raw = sys.stdin.read()
    else:
        raw = Path(args.filefrag_input).read_text(encoding="utf-8")

    block_size, extents = parse_filefrag(raw)
    script = build_uboot_script(
        extents=extents,
        block_size=block_size,
        part_start_sector=args.part_start,
        dest_addr=args.dest_addr,
        mmc_dev=args.mmc_dev,
    )

    out_txt = Path(args.out_txt)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(script, encoding="utf-8")
    print(f"Wrote {len(extents)} extents ({block_size}B blocks) to {out_txt}")

    if args.out_scr:
        mkimage = shutil.which("mkimage")
        if not mkimage:
            raise RuntimeError("mkimage not found in PATH; omit --out-scr or install u-boot-tools")
        out_scr = Path(args.out_scr)
        out_scr.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                mkimage,
                "-A", "arm64",
                "-T", "script",
                "-C", "none",
                "-n", "zllm_load_model",
                "-d", str(out_txt),
                str(out_scr),
            ],
            check=True,
        )
        print(f"Built U-Boot script image {out_scr}")


if __name__ == "__main__":
    main()
