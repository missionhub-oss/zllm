# 关节驱动器与传感器

[drive.c](drive.c) 模拟 22 块电机驱动板、两种无刷电机、减速器和一组公共电源。[network.c](../communication/network.c) 按四路 CAN 的时序投递指令和测量值。关节与总线顺序均为左腿、右腿、左臂、右臂。

## 一次控制周期

每个 4 毫秒控制窗口通常包含 8 个机械步。每个机械步长为 500 微秒，包含 5 次电流控制、10 个 PWM 周期。每次切换功率管或结束死区都重新计算三相电压，按绕组电阻、电感和反电动势求解相电流。电磁转矩经过减速器效率、库仑摩擦和黏性阻尼修正后才施加给 MuJoCo。

```mermaid
flowchart LR
    A["电机目标"] --> B["关节 PD"]
    B --> C["电流 PI 与空间矢量调制"]
    C --> D["逆变器、绕组和减速器"]
    D --> E["MuJoCo 关节"]
    E --> F["AS5600 编码器"]
    F --> B
    F --> C
    D --> G["采样电阻与电流 ADC"]
    G --> C
    D <--> H["共享电池与母线电容"]
    H --> I["分压与电压 ADC"]
    I --> C
    D --> J["板温 NTC 与温度 ADC"]
    J --> C
```

每 100 微秒的第 25 微秒锁存磁编码器计数。第 75 微秒采集的电流用于下一次电流控制。驱动器根据编码器转速估算两个采样时刻之间的电角度变化。板温以 1 kHz 采样，绕组温度由电流、转速和板温估算。控制器据此限制输出。评测另外保存物理模型的绕组温度和周期平均电流。

[接口](drive.h) 中的 `hw_drive_home` 用已知的机械标定姿态消除单圈编码器的起始圈数歧义。定位误差必须小于电机半圈折算到关节侧的 12°。`hw_drive_anchor` 每个机械步更新转子物理位置。上电首次转换后，测量值只在传感器采样时更新，依靠相邻计数差值累计圈数。`hw_drive_feedback` 输出角度、滤波转速、测得的 q 轴电流、母线电压、板温以及六列 12 位原始码。

## 参数与依据

机械构型、供电、控制频率参考 [Berkeley 技术报告第 3 至 5 章](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/Archive/EECS-2025-207.pdf)。节点编号、转矩常数与控制器增益参考 [整机配置](https://github.com/HybridRobotics/berkeley-humanoid-lite-lowlevel/blob/652777cc7c49884e7cd7ddfada758dc1979bf627/robot_configuration.backup.json)。采样和调制时序参考 [Recoil 驱动固件](https://github.com/T-K-233/recoil-motor-controller-besc/tree/3571ab60a05951561abbab2e27c816b67b315bb0/Recoil-Motor-Controller-B-G431B-ESC1/Core) 和 [ST 驱动板资料](https://www.st.com/en/evaluation-tools/b-g431b-esc1.html)。

| 参数 | 6512 | 5010 |
| --- | --- | --- |
| 轴位 | 两腿各 3 个髋轴和膝轴，两臂肩俯仰 | 两腿各 2 个踝轴，两臂其余轴 |
| 数量 | 10 | 12 |
| 极对数、减速比 | 14、15 倍 | 14、15 倍 |
| 转矩常数 | 0.0919 N·m/A | 0.1176 N·m/A |
| 25°C 相电阻与相电感 | 0.1886 Ω、32.5 μH | 0.6193 Ω、85 μH |
| 电流环增益 | 0.1021、5803.1 | 0.2670、7285.9 |
| 电流限制 | 20 A | 12 A，估计值 |
| 关节侧等效转动惯量 | 0.007 kg·m² | 0.002 kg·m² |

三相电流经 3 mΩ 采样电阻和 16 倍反相放大送到 ADC，零电流对应 2048。母线电压经 18 kΩ 与 169 kΩ 分压。板温通过 10 kΩ、B 值 3435 K 的 NTC 与 4.7 kΩ 下拉电阻采集。磁编码器每圈 4096 个计数。原始数据文件 `samples.npz` 中的 `motor` 按时间、关节、通道索引，六个通道依次为 A、B、C 相电流、母线电压、板温和编码器计数。每个机械步保存最近一次转换结果。

6S 电池标称电压为 22.2 V。40 mΩ 总内阻、6.8 mF 母线电容、0.92 传动效率、摩擦、热容、热阻、开关损耗和滤波参数包含工程估算。电机参数与实际装配、测量误差及温升的关系仍需台架标定。

## 独立验证

在 zLLM 根目录执行。程序验证已知初始角的多圈恢复、负载阶跃、正反转回绕、再生制动和电池功率。

```sh
mkdir -p .walk-work
export TMPDIR="$PWD/.walk-work"
cc -std=c17 -O3 -Wall -Wextra -Werror demos/gait/electrical/drive.c \
    demos/gait/electrical/check.c -lm -o .walk-work/check-drive
.walk-work/check-drive
```
