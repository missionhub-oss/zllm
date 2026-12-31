# AX8850 / M5Stack AI Pyramid U-Boot Helpers

Helper scripts for booting 8-core SMP Zephyr (`m5stack_ai_pyramid/ax8850/smp`) and preloading LLM weights into DRAM (`0x200000000`) on Axera AX8850 / M5Stack AI Pyramid boards.

These helpers are completely decoupled from the `zllm` firmware itself; `zllm` only reads weights already present at `CONFIG_LLM_MODEL_PHYS_ADDR` (`0x200000000`) regardless of whether they were loaded via eMMC, SD card, TFTP, or another bootloader method.

## Files

- `atf_boot_stub.S` / `atf_boot_stub.ld` / `atf_boot_stub_el2.S` / `atf_boot_stub_el2.ld` / `build_atf_stub.sh`: builds a 264-byte EL3 handoff trampoline invoking the board's stock ATF BL31 (`0x04801000`) with a TF-A v2 `bl_params_t` pointing `BL33` to Zephyr (`0x280000000`) in either EL1h (default, for bare-metal 8-core SMP) or Non-secure EL2h (`--el2`, linked at `0x2fb000000`, for ZVisor).
- `zvisor/ax8850/host/`: standalone zero Host CPU EL2 ZVisor launcher (`m5stack_ai_pyramid/ax8850/smp_el2`) that partitions all 8 Cortex A55 cores into VM0 pure EL1 `zllm` on `cpu0..6` (7 cores, `UART1` passthrough) and VM1 unmodified Axera Linux 5.15.73 on `cpu7` (1 core, AX8850 NPU MMIO, 7 edge rising SPIs, `ax_perf_bm` bus monitor at `0x08011000` with SPI 35, and 3 GiB 1:1 CMM passthrough) connected via a 64 MiB `ivshmem-flat` window (`0x240000000`).
- `zvisor/ax8850/guest/`: VM1 Linux NPU assets containing `ax8850-zvisor-npu.dts`, `ivshmem_flat_linux.c` (platform driver for `qemu,ivshmem-flat` with configurable `target_peer`, default `0` for VM0 `zllm`), `ax_llm_runtime.{h,c}` (C11 multilayer Pulsar2 LLM and VLM execution runtime with direct KV writes, NEON BF16 argmax, and 24 MHz profiling), `ax_spec_draft.{h,c}` (pure C heuristic suffix and ngram tree drafter for lossless Pulsar2 tree verification), `zllm_npu_daemon.c` (`--mode ax-engine` and `--mode rpc-verify` with streaming `DECODE_BATCH`), and `Makefile`.
- `pack_zaxb.py`: packs any Pulsar2 AX650/AX8850 LLM/VLM directory (`config.json`, `embed_tokens` bin, `*_l<N>_together.axmodel`, `*_post.axmodel`, optional vision encoder, and HuggingFace `tokenizer.json`) into a single `.zaxb` bundle containing native ZLLM BPE tables and NPU graph sections.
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

## 4. Zero-Host-CPU Dual-VM (7+1) ZVisor + AX8850 NPU Boot

In this mode, all 8 Cortex-A55 cores are handed off to two VMs with zero Host pCPUs retained:

- **EL2 ZVisor Host (`zvisor/ax8850/host`)**: boots at `0x280000000`, stages VM0 and VM1 from memory, and hands off all 8 cores on `main()` return.
- **VM0 (`zllm`, pure EL1 Zephyr, `cpu0..6`, 7 cores)**: built from the standard `m5stack_ai_pyramid/ax8850/smp` target with `socs/ax8850_zvisor.{conf,overlay}` (no ZVisor dependency), owns `UART1` (`0x02017000`, SPI 136) and `ivshmem-flat` peer `0`.
- **VM1 (unmodified Axera Linux `Image-5.15.73-axera`, `cpu7`, 1 core)**: owns 1 GiB RAM (`0x140000000`), 3 GiB 1:1 AXERA CMM (`0x180000000`), AX8850 NPU MMIO (8 ranges) + 7 edge-rising SPIs, and `ivshmem-flat` peer `1`.

### Build

```bash
# 1. EL2 ATF boot stub (linked at 0x2fb000000)
./scripts/ax8850/build_atf_stub.sh --el2 build/atf_boot_stub_el2.bin

# 2. EL2 ZVisor Dual-VM launcher (requires ZVisor-enabled Zephyr tree)
west build -p always -b m5stack_ai_pyramid/ax8850/smp_el2 \
  -d build/zvisor-host zvisor/ax8850/host -- \
  -DBOARD_ROOT=$PWD -DSOC_ROOT=$PWD -DDTS_ROOT=$PWD

# 3. VM0 pure EL1 zLLM image
west build -p always -b m5stack_ai_pyramid/ax8850/smp \
  -d build/zllm-vm0 . -- \
  -DBOARD_ROOT=$PWD -DSOC_ROOT=$PWD -DDTS_ROOT=$PWD \
  -DEXTRA_CONF_FILE=socs/ax8850_zvisor.conf \
  -DEXTRA_DTC_OVERLAY_FILE=socs/ax8850_zvisor.overlay

# 4. VM1 stripped NPU DTB
dtc -I dts -O dtb -o build/ax8850-zvisor-npu.dtb zvisor/ax8850/guest/ax8850-zvisor-npu.dts
```

### Pack a Pulsar2 LLM/VLM Model into `.zaxb`

```bash
python3 scripts/ax8850/pack_zaxb.py /path/to/qwen3-0.6b-ax650 \
  -o qwen3-0.6b-w8a16.zaxb \
  --name Qwen3-0.6B-W8A16 --family qwen3
```

### U-Boot Staging and Boot Sequence

The Dual-VM layout reserves `0x290000000..0x2f8000000` (1,664 MiB) for `axmodel_stage`, fitting multi-layer `.zaxb` bundles such as Qwen2.5-0.5B-W4A16 (691 MiB), Qwen3-0.6B-W8A16 (1,086 MiB), and DeepSeek-R1-Distill-Qwen-1.5B-Int4.

```text
mmc dev 0
mmc read 0x04801000 0x2f802 0x80
mmc read 0x286000000 0xf802 0x1b000
tftpboot 0x28a000000 ax8850-zvisor-npu.dtb
tftpboot 0x28a200000 initramfs-npu.cpio.xz
tftpboot 0x28e000000 zllm-vm0.bin
tftpboot 0x280000000 zvisor-host.bin
tftpboot 0x2fb000000 atf_boot_stub_el2.bin
tftpboot 0x28f000000 load_qwen3_06b.scr
source 0x28f000000
dcache flush
go 0x2fb000000
```

At the VM0 `uart:~$` prompt:

```text
zllm device axnpu start
zllm model load npu
zllm model info
zllm chat prompt "Explain what Zephyr RTOS is in two sentences."
zllm bench measure 128 64
```

### Dual Ring 24 MHz Profiling and Host Trace Analysis

Capture synchronized VM0 and VM1 24 MHz `CNTVCT_EL0` events plus PMU, CMM, NPU clock, NPU utilization, and speculative verification snapshots from the VM0 shell:

```text
zllm device axnpu profile pmu
zllm bench measure 34 64 profile
```

Analyze the captured serial log on the host to generate software bubble breakdowns, DDR roofline metrics, and Chrome Trace or HTML reports:

```bash
python3 scripts/profile/analyze_ax650_profile.py serial.log \
  --html report.html --trace trace.json
```
