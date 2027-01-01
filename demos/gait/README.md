# zLLM Gait

Berkeley Humanoid Lite 在同一条室内路线连续跨栏、走跑、上下坡、跳跃和后滚翻。左上角显示 Zephyr 收到的头部相机画面，主画面展示 MuJoCo 中的机器人和地面接触。

**[观看完整录像 · 107 秒 · 720p · 60 帧每秒](media/indoor.mp4)**　[运行与评测指南](GUIDE.md)　[控制算法](policy/README.md)

## 八个动作

| 跨过低栏 | 木地板步行 |
| :---: | :---: |
| ![机器人抬起前脚，跨过低栏后收回后脚](media/step.gif) | ![机器人在走廊木地板上交替迈步](media/walk.gif) |
| **从步行加速到跑步** | **连续跑步** |
| ![机器人进入开阔区域，连续从走路切换为跑步](media/transition.gif) | ![机器人在中庭跑步，左右脚交替落地](media/run.gif) |
| **上坡** | **下坡** |
| ![机器人沿红色橡胶坡道向上行走](media/slope.gif) | ![机器人沿坡道向下行走](media/downhill.gif) |
| **原地跳跃** | **后滚翻起身** |
| ![机器人屈膝蹬地，双脚腾空后落地站稳](media/jump.gif) | ![机器人向后翻转，借助手臂支撑重新站立](media/roll.gif) |

八段 GIF 均截自上方录像，按原速循环播放。这次仿真使用室内场景和随机种子 `112`。机器人跨过约 4.5 厘米高的横杆，完成 4 次走跑切换。跳跃时双脚腾空 0.184 秒，最低点离地约 8.1 厘米。后滚翻时头部没有触地。

## 在本地运行

从仓库根目录执行以下命令。首次运行需要安装 [Zephyr 工具链和系统依赖](GUIDE.md#用-west-打开联仿窗口)。

```sh
python3.12 demos/gait/demo.py --setup
cd .walk-work
source venv/bin/activate
west gait --gait circuit --terrain indoor --seed 112 --camera-hz 25
```

把 `indoor` 换成 `outdoor`、`mountain` 或 `journey` 可以切换场景。空格暂停显示，R 从头回看，Esc 关闭窗口。

## 控制方式

QEMU 模拟 AX650，并提供联合仿真时钟。Zephyr 上的 C17 控制器根据头部图像、IMU、测距、关节编码器和压力反馈，在线计算落脚位置与 22 个关节的指令。MuJoCo 和电气模型计算碰撞、摩擦、驱动力矩、电池压降和电机温升。机器人运行时不调用神经网络。

录像来自开发期间一次通过 26,801 个控制周期回放核验的仿真。视频文件保留了录制时的策略、固件和轨迹摘要。上面的命令使用当前代码运行相同场景，动作细节可能随版本变化。真机表现尚未验证。

[相机与传感器](camera.md) · [人体步态参考](reference/README.md) · [算法迭代记录](iterations/README.md) · [随机测试方法](GUIDE.md#冻结固件后随机测试)
