# zLLM Gait

在 QEMU 的 AX650 主板上运行 Zephyr。CPU 0 以 250 Hz 控制 Berkeley Humanoid Lite 的 22 个关节，CPU 1 读取头部相机，结合 IMU 和测距数据估计道路方向及横向凸起。两条线程都执行 C17 代码。固件复用 zLLM 的 Shell 和 TLG1 遥测。实验会记录原始像素、传感器、关节命令以及结果。所有数据来自仿真。

## 用 West 打开联仿窗口

从仓库根目录初始化一次。需要 Python 3.12、uv、Git、CMake、Ninja、DTC、C 编译器、GLib、Pixman、pkg-config 和 Zephyr SDK 1.0.1 的 AArch64 工具链。

```sh
python3.12 demos/gait/demo.py --setup
cd .walk-work
source venv/bin/activate
west gait
```

`west gait` 构建 AX650 固件并直接打开 MuJoCo 窗口。默认使用种子 104 的乱序道路、步行模式和每秒 50 帧的头部相机。主画面和导出录像共用镜头、模型、背景、材质、光照与阴影。左上角只显示 Zephyr 已读取的帧。空格暂停或继续显示，左右方向键移动两秒，R 从头回看，Esc 关闭。显示控制不会向机器人发送运动指令。结束后窗口保留最后一帧，按 R 可以重播。使用 `--once` 则在结束时关闭。

```sh
west gait --gait run --seed 104
west gait --terrain track --gait walk --camera-hz 25
west gait --build-only
west build -d firmware -t run
```

终端里的 `Verified` 表示记录和控制器复算一致。步行能否通过人体曲线检查要看输出目录 `result.json` 中的 `gait_pass`，具体未通过的指标见 `gait.json` 中的 `failed_checks`。相同场景下，`--camera off` 关闭相机，`--camera monitor` 只做识别，`--camera assist` 将识别结果用于控制。

修改控制器、板卡配置或协议后运行 `west gait`。输入指纹没有变化时会复用固件。`west build -d firmware -t run` 使用已经准备好的构建目录。窗口读取当前仿真的姿态和摄像头记录，跟拍平滑需要约 0.4 秒显示缓冲。图像处理和控制反馈不经过这个窗口。

## 在一条路上跨栏、走跑、跳跃和后滚翻

在完成上面的初始化后，从 `.walk-work` 运行。第一条命令会打开双视角窗口。按空格只能暂停显示，不能给机器人下达动作指令。

```sh
west gait --gait circuit --terrain journey --seed 104 --camera-hz 25
west gait --terrain indoor --seed 131 --camera-hz 25
west gait --terrain outdoor --seed 151 --camera-hz 25
west gait --terrain mountain --seed 145 --camera-hz 25
west gait --gait step --seed 104
west gait --gait jump --seed 104
west gait --gait roll --seed 104
```

这四种环境都可以配合 `--gait auto` 或 `--gait circuit`。只指定环境时默认自动走跑。每条路线沿前方延伸 32 米，终点后保留减速和动作空间。控制器可以在直路内修正方向。当前场景不测试岔路选择、急转弯、楼梯和攀爬。

| 参数 | 地形与可见环境 |
| --- | --- |
| `indoor` | 木地板走廊、中庭、橡胶坡道和门槛 |
| `outdoor` | 园路、沥青路面、桥坡和起伏路段 |
| `mountain` | 林道、开阔路面、山脊或山谷、碎石和低矮横木 |
| `journey` | 走廊或林道出发，经过开阔路段与山路，进入室内 |

每条路包含 11 段。种子决定起点偏移、朝向、段长、路宽、摩擦、光照和坡度。室内坡度在 2.3° 到 4.3° 之间，桥坡在 3.5° 到 5.7° 之间，山路在 4.8° 到 8.4° 之间。开阔路段还会插入湿滑地面、石板或橡胶地面。路面、门槛、横杆和路上的石块参与碰撞，远山、树木和墙面装饰只影响画面。需要能下陷的泥地与能滚动的石子时使用下文的 `field`。

`circuit` 使用同一块主板和同一个 MuJoCo 实例连续运行约 107.4 秒。起点的测距扫描决定是否允许跨栏。中间由相机、IMU 和测距信息决定走跑切换。终点区域按预定时序发起原地跳跃和后滚翻，起身前检查关节与惯性读数。电机温度、供电、机械状态和传感器历史贯穿全程。控制器没有读取路线编号、随机种子、世界坐标或碰撞真值。

横杆位于起步时髋部前方 18.7 至 21.3 厘米，高 3.2 至 5.4 厘米，厚 1.8 至 3.0 厘米。机器人已朝向横杆。跨栏动作要求双脚先后越过，跳跃另测双脚同时离地。现有程序尚不能在任意位置发现高障碍后自行选择助跑、跳远或绕行。

### 各动作的通过标准

| 任务 | 必须满足的条件 |
| --- | --- |
| `route` | 起步站稳，经过全部 11 段并在 72 秒内前进 32 米。至少走跑切换两次，步行距离不低于 2 米，两脚各至少 4 次步行触地和 4 次腾空后交替落地。跑动均速至少 0.56 米每秒且快于步行 |
| `step` | 测距误差不超过 10 毫米，两只脚与横杆重叠期间的最低点都高于杆顶，全程没有接触横杆。完成后两脚都在杆后方且稳定着地 |
| `jump` | 双脚连续腾空至少 120 毫秒，较低一只脚离地至少 5 厘米，髋部升高至少 1.5 厘米，落地后水平位移小于 20 厘米 |
| `roll` | 躯干和手臂参与支撑，头部全程不接触地面。绕横轴后滚一圈，结束角度误差小于 8°，双脚支撑站稳 |
| `circuit` | 上述四项全部通过，过程连续且记录完整 |

终点要连续站稳 3 秒，基座速度不超过 0.05 米每秒。常规行走的倾倒判定保持有效。后滚翻只在该动作开始后的第 2 到第 7 秒允许身体倒置。接触以 2 kHz 记录，关节控制和姿态以 250 Hz 记录。完整条件在 [evaluate.py](evaluate.py)。`roll_completed` 记录完成翻滚及起身的情况，`head_clear` 单独记录头部是否避开地面。头部峰值法向力与冲量由仿真接触求解器计算，不代表真实外壳的耐冲击能力。没有真机或材料损伤试验。

### 冻结固件后随机测试

从初始化后的 `.walk-work` 运行。每次使用新的输出目录。执行前会写入 Git 提交、构建摘要、控制器与环境摘要，然后生成全部试题。每项 10 次，各自要求至少 9 次成功。两组路线各有 2 条室内、2 条室外、3 条山路和 3 条混合路线。五组各用不同种子。每次重启 QEMU，独立复算 C 控制、相机像素、电机和物理过程。超时、错过发送窗口、DMA 错误和第 99 百分位相机延迟超过 24 毫秒都记为失败。保留全部失败，不补测。

```sh
export WALK_WORK="$PWD" TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
./venv/bin/west gait --build-only
./venv/bin/python gait/generalize.py --jobs 4 --out runs/generalization
./venv/bin/python gait/generalize.py --jobs 4 --draw runs/generalization/draw.json --out runs/replay
./venv/bin/python gait/test_terrain.py
./venv/bin/python gait/test_survey.py
```

只复测一个项目时可以加 `--tasks circuit`。复用 `--draw` 时要选择与原抽题文件相同的项目。进程数只影响并行运行的独立仿真实例数量。每个实例使用 QEMU 的 `icount` 虚拟时间和 25 Hz 头部相机。每次的 `config.json`、`result.json`、`trace.npz`、`camera.npz`、`samples.npz`、`scene.xml`、`zephyr.tlg` 和 `uart.log` 可供审计。原来的 16 米乱序道路和人体曲线评测继续使用 `challenge.py`，成绩分开报告。

## 从核心算法开始

[算法入口与调用顺序](policy/README.md) 说明各阶段如何使用传感器读数。控制算法不依赖 Zephyr 类型或外设寄存器。

| 工作内容 | 代码 |
| --- | --- |
| 运动控制与视觉识别 | [control.c](policy/control.c)、[vision.c](policy/vision.c) |
| 走跑切换、跨栏扫描与连续动作 | [navigation.c](policy/navigation.c) |
| 跳跃、后滚翻与跨栏轨迹 | [actions.c](policy/actions.c)、[hurdle.csv](policy/hurdle.csv)、[求解程序](design/hurdle.py) |
| 步行和跑步参考轨迹 | [stride.c](policy/stride.c)、[preview.c](policy/preview.c) |
| 关节伺服 | [servo.c](policy/servo.c) |
| 步行关键点与离线求解 | [stride.csv](policy/stride.csv)、[求解说明](design/README.md) |
| 应用选择步态和反馈模式 | [app](app/gait.c) |
| 固件启动、线程、时间戳与遥测 | [firmware](firmware/main.c) |
| CAN 编码、传输与排队 | [communication](communication/frames.c) |
| 电机和电池模型 | [electrical](electrical/README.md) |
| 机器人和环境 | [simulation](simulation/robot.py) |
| 公共驱动、Kconfig 和设备绑定 | [驱动](../../src/drivers/ax650x)、[配置](../../src/drivers/Kconfig)、[设备树绑定](../../dts/bindings) |
| QEMU 扩展板、内存和串口 | [ax650x_sim](../../boards/shields/ax650x_sim)、[独立构建与设备接口](../../boards/shields/ax650x_sim/doc/index.rst) |

## 源码依赖与离线恢复

[west.yml](west.yml) 固定 Zephyr、QEMU、MuJoCo、Berkeley Humanoid Lite 及 QEMU 的四个子项目。工作区位于 `.walk-work`，不改动同一台机器上的其他 West 工作区。进入该目录并激活环境后可以查看提交、同步源码或导出压缩包。

```sh
west list zephyr qemu mujoco berkeley -f '{name} {sha}'
west update
west gait --pack-sources Gait-West-sources.tar.gz
```

在另一份 zLLM 检出目录中，使用下列命令从源码包恢复。压缩包是 West 的本地 Git 缓存，包括八个固定提交和冻结清单。还需准备 Python 依赖、SDK 及系统构建工具。使用新目录时先将压缩包复制到仓库根目录。

```sh
python3.12 demos/gait/demo.py --setup --sources Gait-West-sources.tar.gz
cd .walk-work
./venv/bin/west gait
```

QEMU 在单独的构建副本中按顺序应用两个补丁。West 管理的源码保持干净。轨迹生成器使用 West 检出的 MuJoCo 头文件，链接相同版本 Python 包提供的物理引擎动态库。构建时核对源码提交与运行库版本。Python 依赖见 [requirements.txt](requirements.txt)。

## 导出录像与网页

在 zLLM 根目录操作。需要 Python 3.12、uv、Git、C 编译器、CMake、Ninja、DTC、pkg-config、GLib、Pixman、Zephyr SDK 1.0.1 的 AArch64 工具链、FFmpeg、Node.js 和 npm。QEMU 需要其常规构建依赖。下列命令可直接在已装好 Zephyr SDK 的 macOS 环境执行。

```sh
brew install uv python@3.12 cmake ninja dtc pkg-config glib pixman ffmpeg node
export ZEPHYR_SDK_INSTALL_DIR="$HOME/.tools/zephyr-sdk-1.0.1"
python3.12 demos/gait/demo.py --terrain field --seed 104 --gait both --out .walk-work/runs/gait
```

[入口程序](demo.py) 按 [实验配置](experiment.toml) 构建和评测。模型加载规则在 [robot.py](simulation/robot.py)，三维回放依赖在 [web/package-lock.json](web/package-lock.json)。工具将依赖、中间产物和实验输出放在 Git 忽略的 `.walk-work/` 下。

打开 `gait.html` 可以切换步行和跑步、旋转视角、暂停和拖动进度条。支持 WebGL 2 的浏览器还可以点「头部」查看相机录像。手机可以直接播放 `walk/gait.mp4` 和 `run/gait.mp4`。录像以每秒 60 帧跟拍全身，左上角同步显示 Zephyr 已收到的相机画面。青色短线标记固件检测的横向特征，琥珀色边框表示上次曝光距今超过 120 毫秒。已有实验目录会保留，再次运行时使用新的输出路径或省略 `--out`。

已有本地环境时，可以设置 `ZEPHYR_BASE` 指向 Zephyr `v4.5.0-rc2` 的 west 工作区源码目录，设置 `WALK_QEMU` 指向由本补丁构建的 `qemu-system-aarch64`。默认按 [QEMU 固定提交](https://github.com/processmission/qemu/commit/2011cb7c9eb33f5d8b19e52688a5bdd7f4f91738) 构建。Linux 无显示环境可以设置 `MUJOCO_GL=egl` 并安装 EGL 驱动。仅需要运行评测时可传 `--no-video`。

## 头部相机与十次随机测试

[相机驱动与识别原理](camera.md) 说明光学模型、外设地址、双缓冲、时间戳、识别方法和断帧处理。构建程序依次应用 [时钟与网关补丁](patches/ax650x-clock.patch) 和 [相机补丁](patches/ax650x-camera.patch)。使用本地 QEMU 时同样需要这两份补丁。

`field` 把山坡、泥地、碎石、湿滑路面、木地板、橡胶、土路和障碍物重新排列。每个坡道保留连续的上坡、坡顶和下坡。仿真还会随机改变路宽、路肩、标线、立柱间距、横杆材质和斜放角度、照明、磁场方向、摩擦与初始姿态。摄像头不接收地图、随机种子和材质编号。`trail` 保留路段顺序，改变各段参数。`track` 使用下表的固定布局。这三种场景默认开启视觉反馈。

完成上面的构建后，在仓库根目录运行以下命令。第一条评测命令重放[最初抽取的十个场景](iterations/field10.json)。这些场景已经用于算法开发，应当按回归测试解读。第二条评测命令从系统随机源重新抽取十个场景。两组记录分别保存。

```sh
export TMPDIR="$PWD/.walk-work"
export PYTHONDONTWRITEBYTECODE=1
PY="$PWD/.walk-work/venv/bin/python"
DEMO="$PWD/demos/gait"
OUT="$PWD/.walk-work/runs/field10"
"$PY" "$DEMO/challenge.py" --draw "$DEMO/iterations/field10.json" --out "$OUT-repeat"
"$PY" "$DEMO/challenge.py" --out "$OUT-new"
```

[测试程序](challenge.py) 先记录 Git 提交、固件、QEMU、策略、配置和评分规则，再从系统随机源抽取十个互异种子。步行和跑步交替各五次，每次重新启动 QEMU、传感器、电气模型和 MuJoCo。每次都独立复算所有像素与物理过程。失败和执行错误保留在 `trials.jsonl`，不补测。

十次测试的 `completed` 要求完成路线、通过姿态检查、没有错过 4 毫秒控制周期和 250 微秒发送时段、没有 DMA 错误或溢出，图像首次用于控制的延迟第 99 百分位不超过 24 毫秒。跑步还需满足速度和各段腾空检查。`success` 对步行额外要求通过独立人体曲线检查。两种计数分别以 9 次为通过线，见 `summary.json`。仿真测试不能替代真机验收。

## 16 米综合跑道

在同一条路上分别步行和跑步。两次使用同一个 Zephyr 固件，每次从静止开始，途中连续通过 12 个路段，越过 16 米的终点线后减速并站稳。一条命令完成构建、执行、复核和录像。打开输出目录中的 `gait.html` 即可切换两次回放。两个原速视频分别保存在 `walk/gait.mp4` 和 `run/gait.mp4`。

```sh
python3.12 demos/gait/demo.py --terrain track --gait both --out .walk-work/runs/track
```

只需要一种步态时，使用 `--gait walk` 或 `--gait run`。已有固件时，可以直接执行以下命令再跑一次。

```sh
export TMPDIR="$PWD/.walk-work"
export PYTHONDONTWRITEBYTECODE=1
PY="$PWD/.walk-work/venv/bin/python"
DEMO="$PWD/demos/gait"
OUT="$PWD/.walk-work/runs/track_run"
"$PY" "$DEMO/run.py" --terrain track --gait run --out "$OUT"
"$PY" "$DEMO/verify.py" "$OUT"
"$PY" "$DEMO/render.py" "$OUT" --output "$OUT/gait.mp4"
"$PY" "$DEMO/render.py" "$OUT" --output "$OUT/gait.html"
```

固件包含短程步行、短程跑步、长程步行和长程跑步四份参考轨迹。Zephyr Shell 分别接受 `zllm gait start`、`zllm gait start run`、`zllm gait start track_walk` 和 `zllm gait start track_run`。程序启动后不再接收人工步态指令。长程步行计划 86 步，每步 440 毫秒。长程跑步计划 100 步，每步 268 毫秒。路面类型、碰撞结果、全局位置和评测结果均不传入控制器。终点线只供评测，机器人根据选定的步数减速，停止位置会随摩擦和滑动距离变化。

可用 `ffprobe -v error -show_entries format_tags=comment .walk-work/runs/track/run/gait.mp4` 查看录像绑定的提交、固件、策略、种子、地形、场景和原始轨迹摘要。用 `verify.py` 核验对应的实验目录。摘要可检查文件是否对应，无法证明真机执行。

### 路面与障碍物

[跑道模型](simulation/track.py) 以米为单位，宽 1.84 米。表中是种子 0 的滑动摩擦系数。其他种子按同一个比例改变各路面的摩擦。地面接触优先级高于脚掌，每次接触均记录物理引擎实际使用的系数。

| 距起点 | 路面和障碍物 | 摩擦系数 |
| --- | --- | --- |
| 0 至 1.35 | 平整起步区 | 0.88 |
| 1.35 至 2.70 | 光滑木地板 | 0.46 |
| 2.70 至 4.05 | 粗糙橡胶 | 1.16 |
| 4.05 至 5.45 | 湿滑地砖 | 0.24 |
| 5.45 至 6.95 | 有凸起和凹陷的土路 | 0.73 |
| 6.95 至 8.40 | 58 块嵌石和 8 颗可滚动的扁石 | 0.72，松动石子为 0.60 |
| 8.40 至 9.70 | 泥地，8 个可分别下沉和回弹的接触面 | 0.47 |
| 9.70 至 11.60 | 10 毫米圆杆、15 毫米橡胶减速带和两侧立柱 | 0.91，减速带为 0.98 |
| 11.60 至 13.20 | 上坡，最大坡角 8° | 0.96 |
| 13.20 至 14.00 | 坡顶平台，高约 15.6 厘米 | 0.94 |
| 14.00 至 15.60 | 下坡，最大坡角 8° | 0.96 |
| 15.60 起 | 终点和减速区 | 0.88 |

通过 `--start-m 11.15` 可将减速带到坡脚的间距从 70 厘米缩短到 25 厘米。坡角通过 `--slope-deg` 调整。所有石子、横杆、减速带和立柱都参与碰撞。松动石子有独立质量和六个运动自由度。泥地用带弹簧和阻尼的竖直滑动面近似承重、下陷和耗能。湿滑区使用低摩擦接触。[材质代码](simulation/surfaces.py) 只负责外观。模型未求解积水流动、泥浆飞溅、土壤塑性形变或含水量变化，摩擦和刚度参数未经现场标定。

### 传感与判定

身体前方的四束测距光线每 20 毫秒采样一次。光线与机器人和环境的实际几何体求交，量程为 40 至 1500 毫米，模拟 1.5 毫米标准差的测量噪声，量化到 1 毫米，延迟 4 毫秒后写入外设寄存器。固件结合 IMU 姿态估算前方高差，比较远近测量并过滤遮挡。跑步时还用髋、膝编码器估计骨盆相对支撑踝的位置，按误差改变下一脚的落点。开发阶段使用 GPT 6.3 Astra 和 Gemini 4 Neon。运行过程中只执行 C 控制代码。

步行使用 VQF 融合陀螺仪、加速度计和磁场采样，跑步使用六轴惯性估计。两者均以站稳后的朝向为基准。默认磁场向量为 `(0, 24, -37)` 微特斯拉，`field` 随机旋转水平分量。磁力计采样频率 50 Hz，量化间隔 0.05 微特斯拉，每轴零偏和噪声标准差分别为 0.04 和 0.12 微特斯拉。模型没有模拟电机磁干扰和附近钢结构造成的局部畸变。[固件策略](policy/control.c) 的 `hw_use_compass` 选择姿态报告类型。网关用报告首字的最高位标识磁场融合状态。固件收到错误的报告类型时拒绝发送控制命令。

验收以通过终点线、最大横向偏移不超过 65 厘米、没有跌倒和身体触地、在终点区连续站稳 3 秒为基础。双脚必须在每段路面分别累计接触至少 50 毫秒，碰到立柱会判定失败。步行限时从起步算 45 秒。跑步还要求从起步到越过终点线的平均速度不低于 0.58 米每秒，左右脚分别至少 12 次在对侧脚离地后落地，并且每一段都有有效腾空。每次有效腾空须连续至少 12 毫秒，按每 0.5 毫秒的物理接触记录核对。同脚反弹不计入。人体参考数据来自平地步行，跑步单独评测。

单次结果中 `motion_pass` 表示是否完成路线，`posture_pass` 表示姿态检查。步行的 `gait_pass` 采用独立人体参考，跑步的 `running_pass` 采用速度和腾空检查。`success` 要求对应的检查同时通过。`result.json` 中的 `track` 包含各段实际摩擦、脚底滑移速度、泥地沉降和松动石子的位移。速度按接触点相对地面的切向速度计算，同一只脚有多个接触点时按法向力加权。统计排除法向力不足 20 牛的轻触。

### 固定布局的百次回归评测

下面的命令使用同一份固件。两组测试使用配对的 100 个种子，从 82001 到 82100，随机化姿态、摩擦、电池、电机、编码器、通信延迟和负载。每次试验都会重新启动主板。先保存全部种子、轨迹、控制代码和固件摘要，再启动首个试验。按 [实验配置](experiment.toml) 统计，单项至少 95 次成功且没有执行错误才通过。保留未通过和提前停止的记录。测试程序按完整验收结果返回退出码，行走通过率与人体步态通过率分开统计。

```sh
"$PY" "$DEMO/batch.py" test --terrain track --gait walk --jobs 4 --out .walk-work/runs/test_walk
"$PY" "$DEMO/batch.py" test --terrain track --gait run --jobs 4 --out .walk-work/runs/test_run
"$PY" "$DEMO/run.py" --terrain track --gait run --seed 82001 --out .walk-work/runs/repeat_run
"$PY" "$DEMO/verify.py" .walk-work/runs/test_run/82001 --compare .walk-work/runs/repeat_run
"$PY" "$DEMO/verify.py" .walk-work/runs/track_run --physics
"$PY" "$DEMO/test_io.py" .walk-work/runs/track_run --out .walk-work/runs/track_faults
```

`--physics` 以记录中的初始条件、随机种子、QEMU 虚拟时钟及命令延迟重新初始化 MuJoCo 和全部传感器。复算时重新执行主机上的同源 C 控制器，逐项检查关节命令、原始采样、相机像素、自由基座运动、石子、泥地和接触记录。精确比较适用于相同的主机、图形驱动和依赖版本。常规 `verify.py` 用记录的原始像素重算识别结果和控制命令。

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

坡角用度数表示，默认 5°。每段坡道的水平长度为 1.50 米，5° 时高差约 13.12 厘米。中间平台长 0.65 米。第一段坡道从前方 0.80 米开始，可用 `--start-m` 在 0.35 至 1.25 米之间调整。坡道宽 1.20 米。[地形生成程序](simulation/terrain.py) 根据端点构造 MuJoCo 碰撞体，重力始终朝下。每次都从水平地面起步。录像和交互回放使用实验记录的地形和关节位置，青色边缘表示坡道。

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
    M --> C["头部光学相机 25 Hz"]
    C -->|RGB888| A["QEMU 相机接收器"]
    A -->|DMA 与中断| V1["Zephyr 视频驱动与 CPU 1"]
    G -->|曝光时的姿态与测距| V1
    V1 -->|道路方向、纹理与凸起候选| Z
    I --> G
    G -->|中断与寄存器| Z
    M --> V["独立评测与回放"]
```

* [步行规划器](policy/stride.c) 从 155 个物理关键点插值生成两种步行参考和一对坡道修正表。[跑步规划器](policy/preview.c) 使用 MuJoCo 的 C 接口求解双腿逆运动学，修正骨盆轨迹并计算前馈力矩。两者都在构建时执行。[固件](CMakeLists.txt) 和主机复算程序使用相同的轨迹与坡道修正表。常规构建直接使用已提交的关键点，重算关键点的方法见[离线设计](design/README.md)。
* [在线控制](policy/control.c) 在 Zephyr 中读取实际收到的姿态和角速度，按支撑状态修正左右腿。程序不会读取 MuJoCo 的全局位置、接触真值或评测得分。主控没有链接推理引擎、官方步态权重或 NPU 驱动。
* [本地伺服回路](policy/servo.c) 每 0.5 毫秒使用关节测量值计算力矩请求。[驱动板模型](electrical/README.md) 计算 10 kHz 电流环、20 kHz PWM、三相电流、电池压降、再生和温升。机械引擎接收减速器输出的实际力矩。初始位姿只在复位时写入。控制期间基座和足部均由物理引擎积分。
* [传感器](simulation/sensors.py) 对陀螺仪和加速度计读数施加偏置、采样噪声与量化，用 VQF 估计姿态。每毫秒更新一次估计，每 5 毫秒发送一次姿态。姿态传感器器件内部算法、USB 控制器和轴承间隙未经真机标定。
* [接触记录](simulation/contacts.py) 独立采集足底接触、受力、相对滑动和腾空事件。测距读数与足底接触记录相互独立，只有前者通过网关发给主控。网关在 IMU 报告之后的三个寄存器中保存四个 16 位距离码和一个 32 位采样时间。读数为零表示超出量程，超过 30 毫秒未更新会停止发出新指令。

### 通信与时钟

使用 `m5stack_ai_pyramid/ax8850/smp` 板级定义和 `ax650x-pyramid` 机型，固定 8 个 Cortex A55、2 GiB RAM、GICv2 和 24 MHz 通用定时器。运动与图像线程分别绑定逻辑 CPU 0 和 CPU 1。UART0 只承担 `zllm gait start`、`zllm gait status` 和启动日志。

在 `0x2f000000` 上增加可选的仿真外设，使用 SPI 200 通知固件。该网关代表外接 CAN 和 IMU 适配器，四路总线分别连接左右腿和左右臂。帧经过 QEMU 的四个 `CanBusState`，Zephyr 从 MMIO 队列收发。[报文编码](communication/frames.c) 参考 [Berkeley 底层协议](https://github.com/HybridRobotics/berkeley-humanoid-lite-lowlevel/tree/652777cc7c49884e7cd7ddfada758dc1979bf627) 和 [电机固件](https://github.com/T-K-233/recoil-motor-controller-besc/tree/3571ab60a05951561abbab2e27c816b67b315bb0)。PDO2 携带位置与速度，PDO3 携带位置与力矩，SDO 读取母线电压。左右腿沿用公开的电机方向，手臂采用模型坐标，真机需要校准。

宿主机通过共享内存交换外部设备报文、实验序号和测量记录。[总线时间模型](communication/network.c) 将四路 1 Mbit/s 经典 CAN 并行推进，每个端口按顺序收发，按每帧 135 μs 预留占用时间。该模型在帧级计算排队和到达时间，尚未逐位模拟物理收发器、动态位填充和传输错误重发。驱动板上的 ADC、编码器和电流环是 C 器件模型，尚未逐块运行真实电调固件。

[同步程序](communication/bridge.py) 从 QMP 读取 `QEMU_CLOCK_VIRTUAL`。QEMU 用 `-S` 暂停启动。在第一条指令执行前设置虚拟定时器。默认的 `icount` 模式在虚拟时间达到 250 毫秒时检查 Shell，随后每 4 毫秒发送一个启动命令字节。500 毫秒时确认固件进入运行状态并开始正式采样。实际暂停时刻以 QMP 读数为准。其他模式的启动、计时和复核方法见 [性能实验](timing/README.md)。

每个控制窗口由主板虚拟定时器触发暂停，传感器和机械模型推进到该时刻，再继续运行 CPU。主机计算期间虚拟时间停止。未满一个 0.5 毫秒机械步的余量保留到下一个窗口。指令到达之前保持上一条目标。用单线程 TCG 和 `-icount shift=4,align=off,sleep=off` 复测。该指令计时模型不能预测 AX650 实板的最坏执行时间。详见 [QEMU 计时说明](https://www.qemu.org/docs/master/devel/tcg-icount.html)。

网关在采样后的第 250 微秒开放本周期的 CAN 发送。如果固件尚未算完，网关等到固件实际交付命令才发送。总线延迟、排队和逐帧占用时间另计。`tx_phase_overruns` 记录晚于该时刻完成的周期数，`missed_deadlines` 记录错过 4 毫秒控制周期的次数。加上 `--tx-phase-us 0` 可以复测固件交付后立即启动发送的方式。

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
* 三项都通过才计入完整成功率。`batch.py test` 的百次回归要求至少 95 次完整成功且无执行错误。测试输出包含失败记录，未通过时返回非零退出码。十次随机测试使用上文单独列出的规则。

## 实验产物

| 文件 | 内容 |
| --- | --- |
| `config.json`、`result.json` | UTC 时间、Git 提交、工作目录状态、固件及策略标识、物理参数、耗时、验收结果与文件摘要 |
| `trace.npz` | 每个控制窗口的输入、输出、关节姿态、触地、功率、能耗、CAN 帧、采样及到达时间 |
| `camera.npz` | 相机开启时的 RGB888 原始画面、曝光和送达时刻对应的控制周期 |
| `samples.npz` | 每 0.5 毫秒留存 22 轴的相电流、母线电压、温度、编码器原始码和地面接触，每毫秒留存 IMU 样本，每 20 毫秒留存四束测距和磁力计原始码 |
| `uart.log`、`zephyr.tlg` | 主板启动、固件标识、Shell 启动命令、每个控制周期的 Zephyr 遥测 |
| `gait.json` | 各通道误差、支撑时间、周期分数和失败项 |
| `frozen.json`、`trials.jsonl`、`summary.json` | 批次冻结清单、逐次记录、成功次数和执行错误 |

参见 [算法迭代记录](iterations/README.md)。使用的机械模型来自 [Berkeley Humanoid Lite](https://lite.berkeley-humanoid.org/)，模型及改色、网格简化等派生资产遵循 [CC BY SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。数据派生结果遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。QEMU 补丁遵循原项目许可。实验中的动作和电流均为仿真输出，尚无真机成功率、真机标定结果或真机录像。
