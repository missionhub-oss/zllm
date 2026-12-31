# M5Stack AI Pyramid (AX8850) 上的 Zephyr Qwen3 推理与全功能验证

验证平台为 M5Stack AI Pyramid（SoC: Axera AX8850 / AX650C，8 × Cortex-A55 @ 1.5 GHz，8 GiB LPDDR4X），原厂 U-Boot 为 `U-Boot 2020.04`。调试串口使用 UART1（`0x02017000`，U-Boot `eserial1`），配置 **115200 波特率、8N1、无流控**。

测试环境为 Zephyr `v4.5.0-rc2` 与 Zephyr SDK 1.0.1，推理后端为 ARM64 NEON + DotProd (SDOT) + FP16 + LSE。

## 1. 构建

在包含 `zephyr/` 与 `zllm/` 的 west 工作区执行，板级、SoC 与设备树均自包含在 `zllm` 仓库中：

```bash
west build -p always -b m5stack_ai_pyramid/ax8850/smp -s zllm -d build/ax8850-zllm -- \
  -DBOARD_ROOT="$PWD/zllm" -DSOC_ROOT="$PWD/zllm" -DDTS_ROOT="$PWD/zllm"
```

如需构建 Zephyr 单元测试固件（Ztest）：

```bash
west build -p always -b m5stack_ai_pyramid/ax8850/smp -s zllm/tests/zephyr/zllm -d build/ax8850-ztest -- \
  -DBOARD_ROOT="$PWD/zllm" -DSOC_ROOT="$PWD/zllm" -DDTS_ROOT="$PWD/zllm"
```

如需构建单核直启版本（无需 ATF BL31 跳板，直接由 U-Boot `booti` 启动）：

```bash
west build -p always -b m5stack_ai_pyramid/ax8850 -s zllm -d build/ax8850-zllm-up -- \
  -DBOARD_ROOT="$PWD/zllm" -DSOC_ROOT="$PWD/zllm" -DDTS_ROOT="$PWD/zllm" \
  -DCONFIG_SMP=n -DCONFIG_MP_MAX_NUM_CPUS=1 -DCONFIG_SCHED_CPU_MASK=n \
  -DCONFIG_SCHED_CPU_MASK_PIN_ONLY=n -DCONFIG_PM_CPU_OPS=n \
  -DCONFIG_POWEROFF=n -DCONFIG_REBOOT=n
```

## 2. 40-bit DDR 内存布局

AX8850 物理内存位于 `[0x100000000, 0x300000000)`（8 GiB），需开启 `CONFIG_ARM64_VA_BITS_40=y` 与 `CONFIG_ARM64_PA_BITS_40=y`。

| 用途 | 物理地址范围 | 大小 | 说明 |
| --- | --- | ---: | --- |
| 原厂固件保留区 | `[0x100000000, 0x140000000)` | 1024 MiB | OP-TEE / RISC-V / VDSP 保留区，不触碰 |
| `LLM_ARENA` | `[0x180000000, 0x1c8000000)` | 1152 MiB | 重排权重、KV cache、Scratch 与 3-Zone Arena |
| `LLM_MODEL` | `[0x200000000, 0x240000000)` | 1024 MiB | 预加载 `.asmbin` / `.gguf` 权重区（只读） |
| Zephyr `dram` | `[0x280000000, 0x288000000)` | 128 MiB | Zephyr 内核与栈空间 |
| ATF 跳板 | `0x288000000` | 264 B | 可选，用于 8 核 SMP 拉起原厂 ATF BL31 |
| U-Boot 运行区 | `[0x2fbe00000, 0x300000000)` | ~66 MiB | 原厂 U-Boot 重定位区与 FDT |

`LLM_ARENA` 与 `LLM_MODEL` 由 [socs/ax8850_smp.overlay](../socs/ax8850_smp.overlay) 映射为 2 MiB 对齐的 Normal Write-Back 内存。

## 3. 权重加载与 8 核 SMP 引导

`zllm` 固件本身不绑定具体介质，只要在进入 Zephyr 前将模型权重预加载至 `0x200000000`（如 Qwen3-0.6B `.asmbin` v2，643,469,504 字节，CRC32 `2e1495b4`）即可使用 `zllm model load`。

原厂 U-Boot 直接执行 `booti` 时不会加载 `atf`（BL31），因此 EL3 无 PSCI 服务。要拉起全部 8 颗 Cortex-A55 核心，可配合 [scripts/ax8850/](../scripts/ax8850/README.md) 中的 `atf_boot_stub.bin` 经由原厂 ATF BL31（`0x04801000`）进入 Zephyr；同时 AX8850 的 DynamIQ Cortex-A55 使用 `MPIDR Aff1=0..7, Aff0=0` 搭配 GIC-400（GICv2），[soc/axera/ax8850/gic_sgi.c](../soc/axera/ax8850/gic_sgi.c) 自动将 `Aff1` 映射为 GIC-400 CPU 目标位掩码以确保 8 核间调度与 FPU IPI 正常工作。

详细 U-Boot 加载脚本生成与启动命令见 [scripts/ax8850/README.md](../scripts/ax8850/README.md)。

## 4. 真机实测结果

启动逐核探针确认 8 颗 Cortex-A55（`MIDR=0x412fd050`、`DotProd=1`、`Atomic=2`、64 B D-cache 行）全部上线，推理入口固定在 CPU 0。

### Qwen3-0.6B Q8_0 吞吐与线程扩展性（`zllm bench sweep`）

| 推理线程 | `pp34` (tok/s) | `tg64` (tok/s) | 说明 |
| --- | ---: | ---: | --- |
| 1 × Cortex-A55 | 10.81 | 5.00 | 单核基线 |
| 2 × Cortex-A55 | 21.03 | 8.38 | 1.95× prefill |
| 4 × Cortex-A55 | 40.61 | 14.52 | 3.76× prefill |
| 6 × Cortex-A55 | 56.56 | 15.54 | 5.23× prefill |
| 8 × Cortex-A55 | **75.23** | **17.18** | **6.96× prefill**，8 核负载均衡度 99.8% |

- `zllm model load`：8 核权重重排初始化耗时 **170.7 ms**
- `zllm bench prefill 128`：**76.02 tok/s**（1683.87 ms）
- `zllm bench decode 64`（贪心解码一致性）：25 个输入 token（71.41 tok/s）、49 个生成 token（17.44 tok/s），token 序列与 QEMU / RK3588 基线完全一致
- `zllm bench ops`（8 核 `1024×1024` SIMD 微基准）：`Q8_0` 14.17 GOPS、`Q4_0` 15.20 GOPS、`Q4_K` 14.27 GOPS、`Q6_K` 11.40 GOPS、`TQ2_0` 13.03 GOPS、`Q1_0` 8.56 GOPS、`F16` 7.52 GOPS、`DeltaNet` 89.7 us/head、`FWHT-1024` 22.5 us

### 全子系统功能验证

- **多模型与量化自检（`zllm model verify`）**：18 种量化格式、243-state TQ1_0、FWHT-1024 及 15 项 `.asmbin` v1–v4 / GGUF 多架构前向验证全部通过
- **对话与中文 UTF-8（`zllm chat`）**：单轮 `prompt`、多轮 KV 记忆、`effort` 思考预算、`maxgen`、Base64 中文 UTF-8 流式对话与 `buf` 长提示缓冲全部通过
- **多槽位 KV 会话与遥测（`zllm session`）**：Slot 0/1 上下文隔离召回与 `TLG1` 遥测环读写清空全部通过
- **端侧 Mini-GPT 训练（`zllm train`）**：40 步纯 CPU 训练 loss 由 `4.1029` 降至 `2.8104`（val `4.0925` → `2.8786`，**2674.6 tok/s**），plain 与 80×24 Braille TUI 均正常渲染
- **零浮点 JEV1 与 Kernel Surgeon（`zllm guard`）**：JEV1 零浮点自检通过，10,000 次评估平均 **18.1 us/eval**；Surgeon `udf`/`div0`/`spinlock` 策略门控均符合预期
- **Tiny-C 沙盒与自愈（`zllm app`）**：`sysmon`/`cube3d`/`arkanoid` 渲染、主题切换、`fault_div0`/`fault_oob`/`fault_loop` 故障捕获与热修复、`app tool` JSON 调度全部通过

## 5. 无宿主机核心双 VM（7+1）ZVisor + AX8850 NPU 实测

采用无宿主机核心双 VM 形态（EL2 ZVisor 启动后将全部 8 颗 Cortex-A55 移交两个虚拟机，不再保留宿主机核心）：

- **VM0（`zllm`，纯 EL1 Zephyr，7 × Cortex-A55 `cpu0..6`）**：独占 `UART1` 与原生 `ZLLM_ENGINE_AXNPU` 后端，经 `ivshmem-flat` 共享内存（流式批量解码 `DECODE_BATCH`）与门铃中断驱动远端 NPU，同时保留 7 核 CPU 算力。
- **VM1（原厂未修改 Linux `5.15.73`，1 × Cortex-A55 `cpu7`）**：直通 AX8850 NPU 全部 8 段 MMIO、7 路边沿上升沿 SPI 中断、`ax_perf_bm` 总线监视器（`0x08011000`，SPI 35）与 3 GiB 1:1 映射 CMM（`0x180000000..0x240000000`），运行 `ivshmem_flat_linux.ko` 与 C11 多层推理守护进程 `zllm-npu-daemon`。

实测表明 VM1 仅分配 1 颗 Cortex-A55 核心即可完整释放 AX8850 NPU 算力。运行时启用零拷贝 KV 直写、`post.axmodel` 隐状态直连、ARM64 NEON BF16 贪心采样、单 RPC 流式批量解码以及纯代码启发式树形推测解码（无任何额外草稿权重，利用 Pulsar2 既有 `p=128` 预填充图实现严格等价贪心验证），将单步解码软件气泡由 `5.56%`（`2797 us`）压缩至 `0.89%`（`426 us`）。

### 同变量真机对比：7+1 双 VM `zllm` 与原厂 8 核裸机 `axllm`

双方使用完全相同的原厂 Pulsar2 `.axmodel` 权重、无额外草稿权重、相同 6 组提示词与严格贪心解码参数（`temperature=0`、`top_k=1`、`repetition_penalty=1.0`）：

| 模型 | 对比指标 | 原厂 8 核裸机 `axllm` | 7+1 双 VM `zllm` | 倍率 |
| --- | --- | ---: | ---: | ---: |
| `Qwen3-0.6B-W8A16` | 模型加载耗时 / CMM | 3700 ms / 1116 MiB | **1544 ms / 1094 MiB** | **2.40×** |
| `Qwen3-0.6B-W8A16` | 冷启动英文问答（Zephyr / Cache）TTFT | 91.92–92.03 ms | **86.5–86.6 ms** | **1.06×** |
| `Qwen3-0.6B-W8A16` | 冷启动英文问答解码速率 | 20.85–21.01 tok/s | **21.0–21.3 tok/s** | **1.01×** |
| `Qwen3-0.6B-W8A16` | 数学问答 / C 代码纠错解码速率 | 21.16–21.26 tok/s | **24.6–25.8 tok/s** | **1.16–1.21×** |
| `Qwen3-0.6B-W8A16` | 文本复制 / 重复段落解码速率 | 21.18–21.21 tok/s | **48.4–54.4 tok/s** | **2.29–2.56×** |
| `Qwen3-0.6B-W8A16` | `zllm bench measure 128 64`（`tg64`） | 21.26 tok/s（基线） | **62.72 tok/s**（`pp128` 91.52 ms） | **2.95×** |
| `Qwen3-0.6B-W4A16` | 模型加载 / TTFT / 重复段落 / `tg64` | 4280 ms / 80.09 ms / 26.73 tok/s | **1279 ms / 74.8 ms / 58.0 / 57.40 tok/s** | **2.15–2.17×** |
| `Qwen2.5-0.5B-W4A16` | 模型加载 / TTFT / 冷启动 / `tg64` | 3350 ms / 85.85 ms / 38.56 tok/s | **922 ms / 81.2 ms / 38.7–41.7 / 61.55 tok/s** | **1.60×** |

- `Qwen3-0.6B-W8A16` `zllm bench decode 64` 生成的 46 个 token 序列与无优化贪心基线逐项完全一致；冷启动问答与纯 8 核 CPU 相比，`pp128` 提升至 **18.4×**，`tg64` 最高达到 **3.65×**。
- 性能剖析工具链：VM0 与 VM1 通过双 24 MHz 环形缓冲区与 PMU 快照采集跨虚拟机事件，在串口执行 `zllm device axnpu profile pmu` 与 `zllm bench measure 34 64 profile` 后，使用 `python3 scripts/profile/analyze_ax650_profile.py <serial.log>` 生成气泡分解、DDR Roofline、NPU 频率与利用率、推测接受率及 Chrome Trace 报告。
- 双 VM 构建、`.zaxb` 打包与 U-Boot 引导步骤见 [scripts/ax8850/README.md](../scripts/ax8850/README.md)。

## 6. QEMU 仿真与 CI 验证

[`processmission/qemu`](https://github.com/processmission/qemu)（`devel` 分支）提供 `ax650x-pyramid` 机型（8 × Cortex-A55、GIC-400、PSCI SMC、24 MHz 定时器、UART0 `0x02016000`、固定 2 GiB RAM `[0x100000000, 0x180000000)`）。通过 [boards/overlays/m5stack_ai_pyramid/qemu-2g.overlay](../boards/overlays/m5stack_ai_pyramid/qemu-2g.overlay) 将控制台切换至 `uart0` 并把内存布局收紧至 2 GiB 范围内即可直接运行 Ztest 与交互固件：

```bash
west build -p always -b m5stack_ai_pyramid/ax8850/smp \
  -s zllm/tests/zephyr/zllm -d build/ztest_ax8850 -- \
  -DBOARD_ROOT="$PWD/zllm" -DSOC_ROOT="$PWD/zllm" -DDTS_ROOT="$PWD/zllm" \
  -DEXTRA_DTC_OVERLAY_FILE="$PWD/zllm/boards/overlays/m5stack_ai_pyramid/qemu-2g.overlay"

python3 zllm/scripts/qemu/run_qemu_ci.py \
  --qemu /path/to/qemu-system-aarch64 \
  --machine ax650x-pyramid \
  --elf build/ztest_ax8850/zephyr/zephyr.elf \
  --expect-passed 15
```
