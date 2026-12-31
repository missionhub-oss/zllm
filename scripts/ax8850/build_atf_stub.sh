#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_BIN="${1:-${SCRIPT_DIR}/atf_boot_stub.bin}"
OUT_DIR="$(dirname "${OUT_BIN}")"
mkdir -p "${OUT_DIR}"

if [[ -n "${CROSS_COMPILE:-}" ]]; then
  AS="${CROSS_COMPILE}as"
  LD="${CROSS_COMPILE}ld"
  OBJCOPY="${CROSS_COMPILE}objcopy"
elif [[ -n "${ZEPHYR_SDK_INSTALL_DIR:-}" ]]; then
  PREFIX="${ZEPHYR_SDK_INSTALL_DIR}/gnu/aarch64-zephyr-elf/bin/aarch64-zephyr-elf-"
  AS="${PREFIX}as"
  LD="${PREFIX}ld"
  OBJCOPY="${PREFIX}objcopy"
else
  AS="aarch64-zephyr-elf-as"
  LD="aarch64-zephyr-elf-ld"
  OBJCOPY="aarch64-zephyr-elf-objcopy"
fi

OBJ="${OUT_BIN%.bin}.o"
ELF="${OUT_BIN%.bin}.elf"
trap 'rm -f "${OBJ}" "${ELF}"' EXIT

"${AS}" -o "${OBJ}" "${SCRIPT_DIR}/atf_boot_stub.S"
"${LD}" -T "${SCRIPT_DIR}/atf_boot_stub.ld" -o "${ELF}" "${OBJ}"
"${OBJCOPY}" -O binary "${ELF}" "${OUT_BIN}"
echo "Built ${OUT_BIN} ($(wc -c < "${OUT_BIN}") bytes)"
