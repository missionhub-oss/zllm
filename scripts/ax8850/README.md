# AX8850 / M5Stack AI Pyramid U-Boot Helpers

Helper scripts for booting 8-core SMP Zephyr (`m5stack_ai_pyramid/ax8850/smp`) and preloading LLM weights into DRAM (`0x200000000`) on Axera AX8850 / M5Stack AI Pyramid boards.

These helpers are completely decoupled from the `zllm` firmware itself; `zllm` only reads weights already present at `CONFIG_LLM_MODEL_PHYS_ADDR` (`0x200000000`) regardless of whether they were loaded via eMMC, SD card, TFTP, or another bootloader method.

## Files

- `atf_boot_stub.S` / `atf_boot_stub.ld` / `build_atf_stub.sh`: builds a 264-byte EL3 handoff trampoline (`atf_boot_stub.bin`, linked at `0x288000000`) that invokes the board's stock ATF BL31 (`0x04801000`) with a standard TF-A v2 `bl_params_t` pointing `BL33` to Zephyr (`0x280000000`, EL1h). This enables PSCI v1.1 so all 8 Cortex-A55 cores come online under Zephyr SMP.
- `gen_uboot_extents.py`: converts Linux `filefrag -v` output plus a partition start sector into a U-Boot `mmc read` script (`.txt` and optional `mkimage` `.scr`), useful when eMMC uses `blkdevparts` without a GPT/MBR partition table.

## 1. Build the 8-Core ATF Boot Stub

```bash
chmod +x scripts/ax8850/build_atf_stub.sh
ZEPHYR_SDK_INSTALL_DIR=/path/to/zephyr-sdk-1.0.1 \
  ./scripts/ax8850/build_atf_stub.sh build/atf_boot_stub.bin
```

Or pass `CROSS_COMPILE=aarch64-linux-gnu-` when using a standard ARM64 toolchain.

## 2. Generate a Fast eMMC Weight-Load Script (Optional)

On the board running Linux, store the model file on eMMC (for example `/var/lib/zllm/qwen3-0.6b-q8_0.asmbin`) and record its partition start sector and extent map:

```bash
cat /sys/block/mmcblk0/mmcblk0p12/start
filefrag -v /var/lib/zllm/qwen3-0.6b-q8_0.asmbin > model.filefrag
```

On the host, generate the U-Boot script (replace `--part-start` with the number printed above, e.g. `352256`):

```bash
python3 scripts/ax8850/gen_uboot_extents.py model.filefrag \
  --part-start 352256 \
  --dest-addr 0x200000000 \
  --out-txt build/load_model.txt \
  --out-scr build/load_model.scr
```

> Note: Regenerate the script whenever the file is rewritten or moved on ext4, because its physical extents may change.

## 3. U-Boot Loading and Boot Sequence

### Load Model Weights to `0x200000000`

Choose any loading path:

- **Via generated eMMC script (~17 s for 614 MiB on 52 MHz eMMC)**:
  ```text
  tftpboot 0x289000000 load_model.scr
  source 0x289000000
  crc32 0x200000000 265a90c0
  ```
- **Via SD card (if a FAT/ext4 SD card is inserted in `mmc 1`)**:
  ```text
  ext4load mmc 1:1 0x200000000 /qwen3-0.6b-q8_0.asmbin
  ```
- **Via TFTP directly**:
  ```text
  tftpboot 0x200000000 qwen3-0.6b-q8_0.asmbin
  ```

### Boot 8-Core SMP Zephyr via Stock ATF BL31

Read the stock `atf` partition payload from eMMC (partition `atf` starts at sector `0x2f800` with a 1 KiB Axera header, so the raw BL31 binary starts at `0x2f802`), load `zephyr.bin` and `atf_boot_stub.bin`, disable caches, and jump to the stub:

```text
mmc dev 0
mmc read 0x04801000 0x2f802 0x40
tftpboot 0x280000000 zephyr.bin
tftpboot 0x288000000 atf_boot_stub.bin
dcache off; icache off; go 0x288000000
```

All 8 Cortex-A55 cores (`MPID 0x000..0x700`) boot into `uart:~$`, where `zllm model load` immediately attaches the weights at `0x200000000`.

### Single-Core Direct Boot (`booti`, No ATF Stub)

If you build the uniprocessor target (`-b m5stack_ai_pyramid/ax8850` with `CONFIG_SMP=n` and `CONFIG_PM_CPU_OPS=n`), U-Boot can boot directly without ATF:

```text
tftpboot 0x282000000 zephyr.bin
booti 0x282000000 - ${fdtcontroladdr}
```
