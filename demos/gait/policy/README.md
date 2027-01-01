# Gait 核心算法

运行中的 AX650 每个控制周期执行 [control.c](control.c)，收到新图像时在另一核心执行 [vision.c](vision.c)。两份文件共 610 行 C。加上生成参考轨迹的 589 行和关节伺服的 17 行，合计 1,216 行。统计包含注释和空行，不含头文件、操作系统、通信与仿真环境。

## 一次决策

```mermaid
flowchart TD
    A["曝光时的 IMU 与测距"] --> V["hw_see"]
    B["头部 RGB 像素"] --> V
    V --> C["hw_view 道路方向、偏移、纹理和凸起"]
    C --> D["gait_step"]
    E["当前关节和惯性观测 hw_input"] --> D
    F["当前步态的参考轨迹 hw_reference"] --> D
    D --> G["hw_control"]
    G --> H["22 轴位置、速度、前馈力矩"]
    H --> I["hw_servo"]
    I --> J["关节力矩请求"]
```

1. [preview.c](preview.c) 在构建时生成站立、重心转移、摆腿、落地和停止的参考轨迹。程序按目标脚掌位姿解逆运动学，再用全身动力学调整骨盆和前馈力矩。短程和长程使用同一套生成规则。参考轨迹生成时还没有抽取测试路面的种子。
2. [vision.c](vision.c) 的 `hw_see` 接收原始图像和曝光时的观测。先由 `level` 估计惯性竖直方向和相机高度，再由 `ground` 把像素投影到局部支撑面。`lane` 拟合道路中心线，`hazards` 区分窄横向特征与单侧边界，`surface` 统计纹理变化。输出格式见 [vision.h](vision.h)。几何估计不使用全局坐标、材质编号或场地朝向。
3. [control.c](control.c) 的 `hw_control` 每 4 毫秒按传感器时间取得一帧动作参考。它比较目标与实际姿态，结合角速度和有限幅的积分项稳定身体。视觉观测通过 `hw_set_view` 更新，未收到新帧时控制线程继续运行。
4. [servo.c](servo.c) 的 `hw_servo` 位于电机侧。对每个关节，把位置误差、速度误差和前馈力矩合成为力矩请求，再交给 [电气模型](../electrical/README.md)。实际力矩受逆变器、电池、电流和温度约束。

## 哪个反馈改动了哪个动作

| 现象 | 检查的函数 | 产生的修正 |
| --- | --- | --- |
| 偏离路中心 | `visual_feedback` | 用相对航向和横向偏移修正目标方向，限制每个周期的变化量 |
| 前方有窄凸起 | `visual_feedback`、`raise_ankle` | 连续两帧的位置一致时提高摆动脚踝，保留短时记忆以覆盖镜头盲区 |
| 上坡或下坡 | `look_ahead`、`adapt_step` | 融合测距和支撑脚角度，修正脚底俯仰、踝高及髋部姿态 |
| 身体后仰 | `adapt_step` | 缩短下一步，同时调整支撑髋部 |
| 跑步时向侧面倾倒 | `lateral_recovery`、`adapt_step` | 根据持续侧倾调整横向落脚点、脚尖和脚底外缘间隙 |
| 图像中断 | `visual_feedback` | 超过 120 毫秒后清除越障记忆，平滑撤去视觉修正 |

## 应用和算法的边界

[应用接口](../app/gait.h) 用 `gait_request` 表达步态和视觉模式。`gait_begin` 选择轨迹并初始化策略状态，`gait_step` 消费一次传感器观测并输出关节命令。[固件](../firmware/main.c) 管理时钟、线程和执行顺序，[通信模块](../communication/frames.c) 管理 22 个关节的节点、方向和单位。公共驱动只收发像素及原始报文。

当前在起步前选择步态。后续高层决策可以提交同一类请求。运动中切换步态还需要处理支撑相位、速度连续性和状态转移。当前固件没有接入决策模型，也不接受运动中的外部遥控命令。

## 修改后如何检查

在已初始化的 West 工作区修改 C 代码后，执行 `west gait --gait run --seed 104`。固定同一个种子，对比 `--camera monitor` 和 `--camera assist`。两次均采集并处理图像，只有后一种会把观测送入步态反馈。确认 `result.json` 中的 `policy_id`、`build.elf`、`track` 和 `video`，再检查 [历史迭代](../iterations/README.md) 和 [独立复核](../camera.md)。
