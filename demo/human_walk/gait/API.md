# 离线机器人步态评测 Python 接口文档

`demo.human_walk.gait` 提供纯 Python 与 `numpy` 实现的离线步态评测接口，运行时仅依赖标准库与 `numpy`，不依赖 `ezc3d`、物理引擎或神经网络，供主程序直接传入仿真或真机采样数组完成评估。

## 模块导出

从 `demo.human_walk.gait` 导入以下常量、数据结构与函数。

```python
from demo.human_walk.gait import (
    CANONICAL_CYCLE_CHANNELS,
    JOINT_NAMES,
    PHASE_POINTS,
    GaitCycleSegment,
    GaitEvaluationResult,
    GaitReference,
    JointMetric,
    MetricCheck,
    detect_gait_cycles,
    evaluate_gait,
    evaluate_single_cycle,
    load_reference,
)
```

## 通道顺序与正负方向约定

当 `angles` 以二维 `numpy.ndarray` 传入时，形状必须为 `(T, 9)`，列顺序严格对应 `JOINT_NAMES`。当以 `dict[str, np.ndarray]` 传入时，键名必须包含全部 9 个通道，每个值均为长度 `T` 的一维数组。

| 列索引 | 通道名 | 正方向 | 负方向 |
| --- | --- | --- | --- |
| 0 | `hip_left` | 左髋前屈（大腿前摆） | 左髋后伸 |
| 1 | `hip_right` | 右髋前屈（大腿前摆） | 右髋后伸 |
| 2 | `knee_left` | 左膝屈曲（小腿后折） | 左膝过伸 |
| 3 | `knee_right` | 右膝屈曲（小腿后折） | 右膝过伸 |
| 4 | `ankle_left` | 左踝背屈（足尖上抬或小腿前倾） | 左踝跖屈 |
| 5 | `ankle_right` | 右踝背屈（足尖上抬或小腿前倾） | 右踝跖屈 |
| 6 | `shoulder_left` | 左肩前屈（上臂前摆） | 左肩后伸 |
| 7 | `shoulder_right` | 右肩前屈（上臂前摆） | 右肩后伸 |
| 8 | `trunk_pitch` | 躯干朝前进方向前倾 | 躯干向后仰倾 |

所有通道以机器人自然直立时的中立姿态为零度。默认输入单位为弧度（`angle_unit="rad"`），可以使用 MuJoCo 与 URDF 的关节角。输入角度值时，显式传入 `angle_unit="deg"`。

## 函数签名

### `load_reference`

```python
def load_reference(
    npz_path: str | os.PathLike[str] | None = None,
    summary_path: str | os.PathLike[str] | None = None,
) -> GaitReference
```

加载参考步态曲线与阈值配置。参数留空时默认读取同目录下的 `reference_gait.npz` 与 `reference_summary.json`。主程序多次评测时可加载一次并复用返回的 `GaitReference` 实例。

### `detect_gait_cycles`

```python
def detect_gait_cycles(
    timestamps: np.ndarray,
    contact: np.ndarray,
    *,
    side: str = "right",
    contact_threshold: float = 0.5,
    min_stance_s: float = 0.12,
    min_swing_s: float = 0.12,
    min_cycle_s: float = 0.40,
    max_cycle_s: float = 2.50,
) -> list[GaitCycleSegment]
```

从单脚触地序列中去抖并切分完整步态周期（同脚着地到下一次同脚着地）。

| 参数 | 类型与形状 | 说明 |
| --- | --- | --- |
| `timestamps` | `np.ndarray`, `(T,)`, float | 严格递增的时间戳，单位秒 |
| `contact` | `np.ndarray`, `(T,)`, bool 或 float | 布尔触地标记、0/1 指示值或垂向地面反力（牛顿） |
| `side` | `str` | `"left"` 或 `"right"` |
| `contact_threshold` | `float` | 非布尔输入判定触地的阈值，0/1 信号默认 `0.5`，力传感器信号建议 `20.0` |
| `min_stance_s` | `float` | 忽略摆动相内部短于该时长的瞬时擦碰，单位秒 |
| `min_swing_s` | `float` | 合并支撑相内部短于该时长的弹跳空隙，单位秒 |
| `min_cycle_s`、`max_cycle_s` | `float` | 有效步态周期时长过滤范围，单位秒 |

返回 `GaitCycleSegment` 列表，每条记录包含 `side`、`start_idx`、`toe_off_idx`、`end_idx`、`start_s`、`toe_off_s`、`end_s`、`duration_s` 与 `stance_ratio`。

### `evaluate_gait`

```python
def evaluate_gait(
    timestamps: np.ndarray,
    angles: dict[str, np.ndarray] | np.ndarray,
    left_contact: np.ndarray,
    right_contact: np.ndarray,
    *,
    angle_unit: str = "rad",
    contact_threshold: float = 0.5,
    reference: GaitReference | None = None,
    min_stance_s: float = 0.12,
    min_swing_s: float = 0.12,
    min_cycle_s: float = 0.40,
    max_cycle_s: float = 2.50,
    drop_first_cycle: bool = False,
) -> GaitEvaluationResult
```

主入口函数，输入完整仿真或实验时间序列，自动检测左右脚完整周期、归一化到 101 个相位点并与 45 名人类参考基准比对。

| 参数 | 类型与形状 | 说明 |
| --- | --- | --- |
| `timestamps` | `np.ndarray`, `(T,)` | 严格递增时间戳，单位秒，至少 4 个采样点 |
| `angles` | `dict[str, np.ndarray]` 或 `np.ndarray` `(T, 9)` | 9 通道矢状面关节角，不允许含 `NaN` 或无穷值 |
| `left_contact`、`right_contact` | `np.ndarray`, `(T,)` | 左右脚触地布尔数组或垂向地面反力数组 |
| `angle_unit` | `str` | `"rad"`（默认）或 `"deg"` |
| `contact_threshold` | `float` | 触地判定阈值，对布尔数组不生效 |
| `reference` | `GaitReference \| None` | 可选复用已加载参考对象 |
| `drop_first_cycle` | `bool` | 存在多周期时是否丢弃起步首个周期以消除加速瞬态 |

当未检测到任何完整步态周期（例如机器人摔倒或原地静止）时，直接返回 `passed=False`、`score=0.0`、`n_cycles_total=0` 与 `failed_checks=("min_gait_cycles",)`，不抛出异常。

### `evaluate_single_cycle`

```python
def evaluate_single_cycle(
    phase_angles: dict[str, np.ndarray] | np.ndarray,
    cycle_duration_s: float,
    stance_ratio: float,
    *,
    side: str = "right",
    contralateral_stance_ratio: float | None = None,
    angle_unit: str = "rad",
    reference: GaitReference | None = None,
) -> GaitEvaluationResult
```

针对调用方已完成单周期切分的轨迹，输入长度为 `M`（`M >= 10`）的单周期关节角数组、周期时长与支撑相比例，内部线性重采样至 101 相位点后返回与 `evaluate_gait` 相同结构的 `GaitEvaluationResult`。

## 返回结果结构

`GaitEvaluationResult` 包含以下核心字段。

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `passed` | `bool` | 全部 21 项阈值检查是否通过 |
| `score` | `float` | 0 至 100 的解析加权综合得分（下肢波形 RMSE 28%、下肢相关系数 22%、时空参数 16%、对侧摆臂 16%、躯干姿态 10%、左右对称 8%） |
| `n_cycles_left`、`n_cycles_right`、`n_cycles_total` | `int` | 左右脚及总有效步态周期数 |
| `failed_checks` | `tuple[str, ...]` | 未通过阈值的检查项名称列表 |
| `checks` | `dict[str, MetricCheck]` | 全部单项检查结果，含实测值、上下限阈值与单位 |
| `joint_metrics` | `dict[str, JointMetric]` | 全部 9 通道的 `rmse_deg`、`nrmse`、`corr`、`rom_deg`、`ref_rom_deg`、`rom_ratio`、`mean_deg`、`min_deg`、`max_deg`、`within_2sd_ratio` 与 `within_p5_p95_ratio` |
| `spatiotemporal` | `dict[str, float]` | 含 `cycle_duration_s`、`cycle_duration_std_s`、`stance_ratio`、`stance_ratio_left`、`stance_ratio_right`、`stance_asymmetry` 与 `cadence_spm` |
| `arm_swing` | `dict[str, float]` | 含 `contralateral_arm_leg_corr`、`ipsilateral_arm_leg_corr`、`arm_swing_rom_deg` 与 `left_right_symmetry_deg` |
| `mean_cycles_deg` | `dict[str, np.ndarray]` | 9 通道归一化均值波形（每通道形状 `(101,)`，单位度） |
| `cycles` | `tuple[GaitCycleSegment, ...]` | 实际参与评测的全部步态周期起止边界 |

调用 `result.to_dict(include_curves=False)` 可导出纯原生 Python 字典用于 JSON 日志落盘，传入 `include_curves=True` 时额外附带 101 点均值波形数组。

## 主程序集成示例

```python
import numpy as np
from demo.human_walk.gait import evaluate_gait, load_reference

ref = load_reference()

# Assume MuJoCo rollout recorded timestamps (T,), joint angles in radians, and vertical contact forces in Newtons
result = evaluate_gait(
    timestamps=sim_time,
    angles={
        "hip_left": q_hip_l,
        "hip_right": q_hip_r,
        "knee_left": q_knee_l,
        "knee_right": q_knee_r,
        "ankle_left": q_ankle_l,
        "ankle_right": q_ankle_r,
        "shoulder_left": q_shoulder_l,
        "shoulder_right": q_shoulder_r,
        "trunk_pitch": trunk_pitch_rad,
    },
    left_contact=left_foot_fz_n,
    right_contact=right_foot_fz_n,
    angle_unit="rad",
    contact_threshold=20.0,
    reference=ref,
    drop_first_cycle=True,
)

print(result.passed, round(result.score, 2), result.failed_checks)
summary_json = result.to_dict()
```
