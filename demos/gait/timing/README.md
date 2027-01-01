# 计时、并行和相机更新率

测试分为固定输入回放、完整联仿和连续图像计算。三种测试分别回答主板处理同一段输入要多久、每个控制周期拿到的画面有多新、多个核能否提高图像吞吐量。

## 固定输入回放

从仓库根目录运行。先按 [运行说明](../README.md) 准备环境并构建。以下命令在同一次跑步中记录原始传感器和相机像素，然后交替使用各个引擎逐周期回放。

```sh
export TMPDIR="$PWD/.walk-work"
export PYTHONDONTWRITEBYTECODE=1
export ZEPHYR_BASE="$PWD/.walk-work/zephyr-ws/zephyr"
export PATH="$PWD/.walk-work/venv/bin:$PATH"
DEMO="$PWD/demos/gait"
OUT="$PWD/.walk-work/runs/timing"
python "$DEMO/run.py" --terrain field --seed 936665959 --gait run --out "$OUT/source"
python "$DEMO/benchmark.py" "$OUT/source" --out "$OUT/replay" --repeats 4
python "$DEMO/benchmark.py" "$OUT/source" --out "$OUT/profile" --profile --repeats 1
```

* `icount` 使用单线程 TCG 和 `shift=4,align=off,sleep=off`。所有虚拟核心都休眠时，虚拟时间可以直接推进到下一个定时器事件。
* `mttcg` 使用 `tcg,thread=multi`。八个虚拟核心由多个宿主线程执行，QEMU 运行期间的时钟按宿主时间推进。暂停期间时钟停止。
* `--engines icount tcg mttcg` 还包含关闭指令计时的单线程 TCG。该模式下八个核心轮流执行，固件启动较慢。所有模式均在收到启动确认后开始计时。启动失败、控制超时和未完成试验单独记录。

[回放程序](../benchmark.py) 使用同一个 Zephyr ELF、同一批 IMU 和电机报文以及相同的相机送达周期。QEMU 仍执行设备 DMA、中断、固件识别和 C 控制器。计时区间不含固件启动、MuJoCo 计算、图像渲染和压缩存盘。每轮核对传感器回读、像素和对应图像的识别结果。在不同的调度时刻读取到不同序号的图像会引起后续关节命令差异，逐轮保留差异计数。

`--profile` 单独构建 [QEMU 插件](probe.c)。插件从 AArch64 ELF 符号定位函数入口和返回，在宿主机记录线程标识与单调时钟。只统计 `hw_control` 和 `hw_see` 两个函数执行区间的交集。它不代表整台机器的 CPU 利用率。插入回调对执行有额外开销，因此分开报告带插件和不带插件的测试。

## 完整联仿

```sh
python "$DEMO/run.py" --terrain field --gait run --seed 936665959 --engine icount --camera-hz 50 --out "$OUT/serial"
python "$DEMO/run.py" --terrain field --gait run --seed 936665959 --engine icount --camera-hz 50 --pipeline --out "$OUT/parallel"
python "$DEMO/verify.py" "$OUT/parallel" --physics --compare "$OUT/serial"
python "$DEMO/run.py" --terrain field --gait run --seed 936665959 --engine mttcg --camera-hz 25 --out "$OUT/multi"
python "$DEMO/verify.py" "$OUT/multi" --allow-host-timing --physics
```

要比较 West 窗口默认的 50 Hz 相机配置，保留并行渲染并关闭跟拍窗口。将上面的 `parallel` 和下面的 `multi50` 作为一组。重复时换用新的输出目录，并交替改变两种引擎的运行顺序。

```sh
python "$DEMO/run.py" --terrain field --gait run --seed 936665959 --engine mttcg --camera-hz 50 --pipeline --out "$OUT/multi50"
python "$DEMO/verify.py" "$OUT/multi50" --allow-host-timing --physics
```

`loop_wall_s` 记录从第一次采样至最后一次物理步的宿主机耗时。`simulation_s` 是物理引擎时间。比较时应同时检查控制周期数、到达时间和完成状态。提前失稳的短记录不能当成同样长度的性能样本。

`feedback_timing.age_at_command_ms_p50` 按每条控制命令完成时刻减去所用图像的曝光时间，统计已有有效帧号的所有周期。中断期间保留旧帧的时间也计入。`first_command_ms_p50` 只在帧号首次出现时统计，反映一帧从曝光到首次输出命令的延迟。提高相机更新率主要减少重复使用旧帧的时间。

`--pipeline` 在另一个宿主进程里根据曝光时的姿态渲染原始像素。到达相机读出时刻后才允许交付。图像分析始终由 Zephyr 完成。默认冻结评测仍使用 25 帧和 `icount`。主机计时实验需要显式使用 `--allow-host-timing` 复核，按记录中的虚拟时刻、命令延迟和图像可用序号重新计算所有传感器与运动。不能把这种回放当作相同调度的保证。

## 连续图像计算

```sh
python "$DEMO/vision_capacity.py" "$OUT/source" --out "$OUT/vision" --repeats 16
```

这项测试单独编译 [Zephyr 测量固件](vision/main.c)，不改动机器人运行镜像。预先加载真实图像和曝光时的传感器记录，去掉摄像头等待、总线和控制周期。预热后轮流用一个、两个和四个核心分别处理不同图像，另测两核同时处理同一幅图。后者在每帧内把路缘与纹理交给一个核，横向特征交给另一个核，通过 Zephyr 信号量同步。计时含任务唤醒和同步，主机按批次计时。每轮与预热结果逐帧比较，最终再与原固件输出逐字段核对。

只有大量独立图像同时就绪时，整帧并行才能获得该测试的吞吐量。此数据无法预测真实 AX650 的单帧延迟或功耗。
