#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="el1"
if [[ "${1:-}" == "--el2" ]]; then
  MODE="el2"
  shift
fi
if [[ "${MODE}" == "el2" ]]; then
  SRC="${SCRIPT_DIR}/atf_boot_stub_el2.S"
  LD_SCRIPT="${SCRIPT_DIR}/atf_boot_stub_el2.ld"
  OUT_BIN="${1:-${SCRIPT_DIR}/atf_boot_stub_el2.bin}"
else
  SRC="${SCRIPT_DIR}/atf_boot_stub.S"
  LD_SCRIPT="${SCRIPT_DIR}/atf_boot_stub.ld"
  OUT_BIN="${1:-${SCRIPT_DIR}/atf_boot_stub.bin}"
fi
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

"${AS}" -o "${OBJ}" "${SRC}"
"${LD}" -T "${LD_SCRIPT}" -o "${ELF}" "${OBJ}"
"${OBJCOPY}" -O binary "${ELF}" "${OUT_BIN}"
echo "Built ${OUT_BIN} ($(wc -c < "${OUT_BIN}") bytes)"
