# 步行和跨栏轨迹的离线求解

日常运行 `west gait` 只需要已提交的 [stride.csv](../policy/stride.csv)。它记录角度、力矩、支撑比例和躯干姿态。构建时 [stride.c](../policy/stride.c) 连接起步、左右交替的周期运动和停步，生成 250 Hz 参考动作与坡道修正表。上板后 [control.c](../policy/control.c) 使用相机、IMU、测距和编码器反馈调节每个关节。求解器只在开发时运行。

## 重算关键点

在 zLLM 根目录操作。先按[运行说明](../README.md)完成环境初始化。下列命令使用独立目录安装 CasADi，避免改变常用的 West 环境。需要读已构建的 `physics.xml` 与 `track_walk.bin`，并使用全新的输出目录。

```sh
export WALK_WORK="$PWD/.walk-work"
export TMPDIR="$WALK_WORK"
export UV_CACHE_DIR="$WALK_WORK/cache"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
(cd "$WALK_WORK" && ./venv/bin/west gait --build-only)
PY="$WALK_WORK/venv/bin/python"
uv pip install --python "$PY" --target "$WALK_WORK/solver" --no-deps casadi==3.8.2
cd demos/gait
PYTHONPATH="$WALK_WORK/solver" "$PY" -m design.solve --out "$WALK_WORK/design" --jobs 4
cmp policy/stride.csv "$WALK_WORK/design/stride.csv"
PYTHONPATH="$WALK_WORK/solver" "$PY" -m design.hurdle --out "$WALK_WORK/crossing"
cmp policy/hurdle.csv "$WALK_WORK/crossing/hurdle.csv"
```

求解器会检查基座的残余合力和力矩，保存五组解及一份新表，输出 SHA256 摘要。它不会覆盖策略。不同平台、线性代数库和 IPOPT 版本可能造成浮点差异。复测指定提交时请保留仓库中的原表。更换表中任意值后重新构建会产生新的策略标识。

## 跨栏

[hurdle.py](hurdle.py) 用 CasADi 和 IPOPT 求解 77 个节点，每两个节点相隔 9 个控制周期。右腿先跨，双脚短暂共同承重，然后左腿跟上。两脚站立间距与步行起步相同，均为 9.2 厘米。摆动时对脚底四角的最小离地高度施加约束，脚落地时限制接触力、力矩、关节速度与驱动电压。目标步长为 33.1 厘米，摆动脚目标高度为 8.5 厘米。实际最低间隙通过接触仿真重新测量。

离线程序把解导出到 [hurdle.csv](../policy/hurdle.csv)。与步行相同，表中各列对应物理量。构建时 [stride.c](../policy/stride.c) 插值得到关节指令。是否执行跨栏由板端实时测距决定。跳跃与后滚翻的节点直接列在 [actions.c](../policy/actions.c)，重建固件无需 CasADi。

## 数据流

```mermaid
flowchart TD
    A["Berkeley Humanoid Lite 与头部相机的物理模型"] --> B["关节运动学与全身逆动力学"]
    C["45 名参考受试者的平均步态"] --> D["周期优化"]
    B --> D
    E["上一轮运动与接触力初值"] --> D
    D --> F["8° 上坡与 8° 下坡"]
    D --> G["起步与停步"]
    D --> H["155 个物理关键点"]
    F --> H
    G --> H
    H --> I["C 构建程序生成参考及修正表"]
```

* [dynamics.py](dynamics.py) 从 MuJoCo 读取几何、关节轴、质量、惯量和转子惯量。自由变量为基座的六个坐标、十二个腿关节和双肩俯仰角。其余手臂关节采用固定参考并随上级连杆运动。程序先在已构建的轨迹上抽取姿态、关节速度和加速度，对照 MuJoCo 的 `mj_rne` 验证固定基座速度时的关节力矩与两脚位置。
* [periodic.py](periodic.py) 用 CasADi 表达非线性约束，由 IPOPT 求解。每半个步态周期有 25 个节点，镜像后形成 880 毫秒的完整周期。标称步长 229 毫米，左右脚掌中心间距 92 毫米。优化变量包括姿态、关节角、双脚六维接触力和力矩。约束包括基座平衡、摆动脚无地面力、足跟与脚尖接触、支撑力矩、速度、估计电压及双脚之间的间距。
* [transition.py](transition.py) 求解从双脚静止到周期步行的过渡，并独立求解最后一步与停止。两段各 40 个关键点。起步的最后一个节点和下一步共用一个时刻，C 程序采用周期动作的边界值。
* [initial.npz](initial.npz) 保存上一轮轨迹的求解初值以及平滑代价的参考值。`q`、`u`、`effort` 和 `ph` 对应周期姿态、接触力与力矩、广义力和归一化相位。`start_*` 与 `end_*` 对应过渡段姿态、接触力与力矩、关节力矩。数据不含路线信息、随机种子、评测输出或神经网络参数。
* [export.py](export.py) 将平地、上坡、下坡各 25 个节点和两个过渡段写成 CSV。每行前两列是运动阶段与节点编号。其后依次是 14 个关节角、14 个关节力矩、左脚承重比例、俯仰角、横滚角和航向角。角度用弧度，力矩用牛米。

优化时的限值只作用于离散节点，电机电压模型也做了简化。实际运动中的跟踪误差、电流饱和、温升、地面摩擦和传感器延迟仍需在[完整联仿](../README.md)中检验。人体参考数据的来源、受试者划分和正负方向见[参考说明](../reference/README.md)。求解器不读取留出受试者的曲线来拟合运动。
