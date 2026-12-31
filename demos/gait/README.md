# zLLM Gait

在 QEMU 的 AX650 主板上运行 Zephyr。演示固件复用 zLLM 的 Shell 和 TLG1 遥测，使用 C17 控制 Berkeley Humanoid Lite 的 22 个关节。启动实验后，机器人自行站立、迈步、减速和停止。所有结果来自仿真。

## 运行

在 zLLM 根目录操作。需要 Python 3.12、uv、Git、C 编译器、CMake、Ninja、DTC、pkg-config、GLib、Pixman、Zephyr SDK 1.0.1 的 AArch64 工具链、FFmpeg、Node.js 和 npm。QEMU 需要其常规构建依赖。下列命令可直接在已装好 Zephyr SDK 的 macOS 环境执行。

```sh
brew install uv python@3.12 cmake ninja dtc pkg-config glib pixman ffmpeg node
export ZEPHYR_SDK_INSTALL_DIR="$HOME/.tools/zephyr-sdk-1.0.1"
python3.12 demos/gait/demo.py --out .walk-work/runs/gait
```

[入口程序](demo.py) 创建 Python 环境，按 [版本配置](experiment.toml) 准备 Zephyr、QEMU 与 [主板补丁](patches/ax650x-clock.patch)，从 [机器人模型仓库](https://github.com/HybridRobotics/berkeley-humanoid-lite-assets/tree/fc90fedd008b1e56a22e3c5221548d6b24f49707) 获取固定版本的 MJCF 与网格。模型加载规则在 [robot.py](robot.py)。Python 依赖在 [requirements.txt](requirements.txt)，三维回放依赖在 [web/package-lock.json](web/package-lock.json)。工具将源码依赖、中间产物和实验输出放在 Git 忽略的 `.walk-work/` 下。

打开输出目录中的 `gait.html` 可以旋转视角、暂停和拖动进度条。浏览器不支持 WebGL 2 时播放同次实验的录像。直接播放 `gait.mp4` 可以查看 1080p、60 帧的原速侧面视频。无需启动网站服务。已有实验目录会保留，再次运行时使用新的输出路径或省略 `--out`。

已有本地环境时，可以设置 `ZEPHYR_BASE` 指向 Zephyr `v4.5.0-rc2` 的 west 工作区源码目录，设置 `WALK_QEMU` 指向由本补丁构建的 `qemu-system-aarch64`。默认按 [QEMU 固定提交](https://github.com/processmission/qemu/commit/2011cb7c9eb33f5d8b19e52688a5bdd7f4f91738) 构建。Linux 无显示环境可以设置 `MUJOCO_GL=egl` 并安装 EGL 驱动。仅需要运行评测时可传 `--no-video`。

## 上坡和下坡

不指定地形时使用平地。下列命令在同一次行走中依次经过起点平地、上坡、坡顶平台、下坡和终点平地。

```sh
python3.12 demos/gait/demo.py --terrain hill --slope-deg 5 --out .walk-work/runs/hill
```

| `--terrain` | 路线 |
| --- | --- |
| `flat` | 全程平地 |
| `uphill` | 上坡后在高处停稳 |
| `downhill` | 下坡后在低处停稳 |
| `hill` | 先上坡，经过平台，再下坡 |
| `valley` | 先下坡，经过平台，再上坡 |

坡角用度数表示，默认 5°。每段坡道的水平长度为 1.50 米，5° 时高差约 13.12 厘米。中间平台长 0.65 米。第一段坡道从前方 0.80 米开始，可用 `--start-m` 在 0.35 至 1.25 米之间调整。坡道宽 1.20 米。[地形生成程序](terrain.py) 根据端点构造 MuJoCo 碰撞体，重力始终朝下。每次都从水平地面起步。录像和交互回放使用实验记录的地形和关节位置，青色边缘表示坡道。

更换坡度或起点无需重新编译固件。构建完成后，在仓库根目录执行以下命令。

```sh
export TMPDIR="$PWD/.walk-work"
export PYTHONDONTWRITEBYTECODE=1
PY="$PWD/.walk-work/venv/bin/python"
DEMO="$PWD/demos/gait"
OUT="$PWD/.walk-work/runs/valley"
"$PY" "$DEMO/test_terrain.py"
"$PY" "$DEMO/run.py" --terrain valley --slope-deg 5 --start-m 0.95 --out "$OUT"
"$PY" "$DEMO/verify.py" "$OUT"
"$PY" "$DEMO/render.py" "$OUT" --output "$OUT/gait.mp4"
"$PY" "$DEMO/render.py" "$OUT" --output "$OUT/gait.html"
"$PY" "$DEMO/batch.py" test --terrain mixed --jobs 4 --out .walk-work/runs/mixed
```

`mixed` 仅用于批量评测。每个种子独立抽取 `hill` 或 `valley`，坡角在 3° 至 5° 之间，起坡位置在 0.55 至 1.10 米之间。抽样使用单独的随机数序列，同一个种子的电气参数和初始条件在不同路线间保持一致。`frozen.json` 在第一轮仿真前记录全部路线和固件摘要。`config.json` 中的 `terrain` 保存单次实验路线。

坡道沿用平地的距离、限时、横向偏移和停稳要求。髋部高度以正下方的路面为基准。左右脚在每段路面的累计接触时间都须达到 50 毫秒，结束时双脚都须接触终点平台。`trace.npz` 的 `ground_z` 和 `ground_contacts` 只用于评测和回放，控制器无法读取。`result.json` 的 `course` 保存各段接触时长和高度范围。

100 次测试中至少 95 次通过行走检查且没有执行错误时，`motion_accepted` 为真。完整验收 `accepted` 还要求同一次试验通过支撑姿态和人体步态检查。现有人体参考来自平地行走，坡道上的人体步态分数仅供诊断。未通过完整验收时，测试命令保留全部结果并返回非零退出码。

## 从采样到动作

```mermaid
flowchart LR
    Z["AX650 上的 Zephyr<br/>C 控制器 250 Hz"] -->|位置、速度、前馈力矩| G["四路 CAN 网关"]
    G -->|PDO2 与 PDO3| D["关节 PD 与电流控制"]
    D -->|三相 PWM| E["电机、减速器与电池"]
    E -->|关节侧实际力矩| M["MuJoCo 自由基座<br/>重力、摩擦与碰撞"]
    M -->|转角与转速| E
    E --> S["电流与电压 ADC<br/>磁编码器与温度采样"]
    S --> D
    S -->|关节反馈| G
    M --> I["加速度计与陀螺仪<br/>VQF 姿态估计"]
    I --> G
    G -->|中断与寄存器| Z
    M --> V["独立评测与回放"]
```

* [预计算程序](policy/preview.c) 使用 MuJoCo 的 C 接口按足部轨迹求解双腿逆运动学。根据全身惯性力和地面反力矩修正骨盆轨迹，计算前馈力矩。构建时生成的参考轨迹随 [固件](CMakeLists.txt) 一起编译。它没有读取正式测试中的传感器记录。
* [在线控制](policy/control.c) 在 Zephyr 中读取实际收到的姿态和角速度，按支撑状态修正左右腿。程序不会读取 MuJoCo 的全局位置、接触真值或评测得分。主控没有链接推理引擎、官方步态权重或 NPU 驱动。
* [本地伺服回路](policy/servo.c) 每 0.5 毫秒使用关节测量值计算力矩请求。[驱动板模型](drive/README.md) 计算 10 kHz 电流环、20 kHz PWM、三相电流、电池压降、再生和温升。机械引擎接收减速器输出的实际力矩。初始位姿只在复位时写入。控制期间基座和足部均由物理引擎积分。
* [传感器](sensors.py) 对陀螺仪和加速度计读数施加偏置、采样噪声与量化，用 VQF 估计姿态。每毫秒更新一次估计，每 5 毫秒发送一次姿态。姿态传感器器件内部算法、USB 控制器和轴承间隙未经真机标定。

### 通信与时钟

使用 `m5stack_ai_pyramid/ax8850/smp` 板级定义和 `ax650x-pyramid` 机型，固定 8 个 Cortex-A55、2 GiB RAM、GICv2 和 24 MHz 通用定时器。控制程序使用一个 Zephyr 线程。UART0 只承担 `zllm gait start`、`zllm gait status` 和启动日志。

在 `0x2f000000` 上增加可选的仿真外设，使用 SPI 200 通知固件。该网关代表外接 CAN 和 IMU 适配器，四路总线分别连接左右腿和左右臂。帧经过 QEMU 的四个 `CanBusState`，Zephyr 从 MMIO 队列收发。[报文编码](src/frames.c) 参考 [Berkeley 底层协议](https://github.com/HybridRobotics/berkeley-humanoid-lite-lowlevel/tree/652777cc7c49884e7cd7ddfada758dc1979bf627) 和 [电机固件](https://github.com/T-K-233/recoil-motor-controller-besc/tree/3571ab60a05951561abbab2e27c816b67b315bb0)。PDO2 携带位置与速度，PDO3 携带位置与力矩，SDO 读取母线电压。左右腿沿用公开的电机方向，手臂采用模型坐标，真机需要校准。

宿主机通过共享内存交换外部设备报文、实验序号和测量记录。[总线时间模型](drive/network.c) 将四路 1 Mbit/s 经典 CAN 并行推进，每个端口按顺序收发，按每帧 135 μs 预留占用时间。该模型在帧级计算排队和到达时间，尚未逐位模拟物理收发器、动态位填充和传输错误重发。驱动板上的 ADC、编码器和电流环是 C 器件模型，尚未逐块运行真实电调固件。

[同步程序](bridge.py) 从 QMP 读取 `QEMU_CLOCK_VIRTUAL`。QEMU 用 `-S` 暂停启动。在第一条指令执行前设置虚拟定时器。虚拟时间达到 250 毫秒时检查 Shell，随后每 4 毫秒发送一个启动命令字节，给 UART 留出处理时间。500 毫秒时确认固件进入运行状态并开始正式采样。实际暂停时刻以 QMP 读数为准。

每个控制窗口由主板虚拟定时器触发暂停，传感器和机械模型推进到该时刻，再继续运行 CPU。主机计算期间虚拟时间停止。未满一个 0.5 毫秒机械步的余量保留到下一个窗口。指令到达之前保持上一条目标。用单线程 TCG 和 `-icount shift=4,align=off,sleep=off` 复测。该指令计时模型不能预测 AX650 实板的最坏执行时间。详见 [QEMU 计时说明](https://www.qemu.org/docs/master/devel/tcg-icount.html)。

## 测试和复现

下列命令使用上面构建的固件。正式批次均使用 QEMU、Zephyr、电气模型、CAN 和传感器。每次试验都重新初始化主板、电机及物理状态。

```sh
export TMPDIR="$PWD/.walk-work"
export PYTHONDONTWRITEBYTECODE=1
PY="$PWD/.walk-work/venv/bin/python"
DEMO="$PWD/demos/gait"
"$PY" "$DEMO/run.py" --out .walk-work/runs/repeat
"$PY" "$DEMO/verify.py" .walk-work/runs/gait --compare .walk-work/runs/repeat
"$PY" "$DEMO/test_io.py" .walk-work/runs/gait --out .walk-work/runs/faults
"$PY" "$DEMO/batch.py" development --jobs 4 --out .walk-work/runs/development
"$PY" "$DEMO/batch.py" validation --jobs 4 --out .walk-work/runs/validation
"$PY" "$DEMO/batch.py" test --jobs 4 --out .walk-work/runs/test
```

* `run.py --seed 0` 使用标称配置。其他种子按配置抽取初始姿态、编码器误差、摩擦、电池电压、电阻、传输延迟和载荷。选项 `--plant ideal` 用于研究电气影响。`--backend native` 只供主机调试和逐帧复算。
* [核验程序](verify.py) 检查记录摘要、时钟顺序、固件标识、TLG1、原始编码器计数、IMU 样本和双向 CAN 报文，在主机重新执行同一份 C 算法并比较关节指令。[故障测试](test_io.py) 从一次真实仿真记录中冻结 IMU 更新、舍弃一帧 CAN 反馈，检查固件是否拒绝异常样本。
* [评测程序](evaluate.py) 分别报告行走、支撑姿态与人体步态。任务要求站立 2 秒，在起步后 15 秒内前进至少 5 米，最大横向偏移不超过 25 厘米，停稳 3 秒。站立膝屈角第 95 百分位不超过 12°。在同脚着地间隔的 35% 至 45% 区间，要求各周期平均膝屈角的中位数不超过 15°，髋屈角中位数不超过 3°。
* [人体评价](reference/README.md) 使用 Horst 等人的 [57 人实测数据](https://data.mendeley.com/datasets/svx74xcrjr/2)。按身高与性别分成 45 人参考组和 12 人留出组。按 `sqrt(0.90 / 0.41)` 换算周期后，比较九条矢状面曲线、支撑比例、对侧摆臂和对称性。0.90 米是成人腿长的近似值。记录保留原始秒数。每侧至少 8 个完整周期，总体指标和至少 80% 的周期均通过才算步态通过。综合分数用于诊断，不能替代通过率。
* 三项都通过才计入完整成功率。冻结实验采用 100 个独立种子，至少 95 次完整成功且无执行错误才通过。测试输出包含失败记录。`test` 在未通过时返回非零退出码。

## 实验产物

| 文件 | 内容 |
| --- | --- |
| `config.json`、`result.json` | UTC 时间、Git 提交、工作目录状态、固件及策略标识、物理参数、耗时、验收结果与文件摘要 |
| `trace.npz` | 每个控制窗口的输入、输出、关节姿态、触地、功率、能耗、CAN 帧、采样及到达时间 |
| `samples.npz` | 每 0.5 毫秒留存一次 22 轴的相电流、母线电压、温度与编码器原始码，每毫秒留存一次 IMU 原始样本 |
| `uart.log`、`zephyr.tlg` | 主板启动、固件标识、Shell 启动命令、每个控制周期的 Zephyr 遥测 |
| `gait.json` | 各通道误差、支撑时间、周期分数和失败项 |
| `frozen.json`、`trials.jsonl`、`summary.json` | 批次冻结清单、逐次记录、成功次数和执行错误 |

参见 [算法迭代记录](iterations/README.md)。使用的机械模型来自 [Berkeley Humanoid Lite](https://lite.berkeley-humanoid.org/)，模型及改色、网格简化等派生资产遵循 [CC BY SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。数据派生结果遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。QEMU 补丁遵循原项目许可。实验中的动作和电流均为仿真输出，尚无真机成功率、真机标定结果或真机录像。
