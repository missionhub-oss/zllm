.. _ax650x_sim:

AX650X 联仿扩展板
#################

适用范围
********

这块虚拟扩展板把 QEMU 的相机接收器和传感器网关接到
``m5stack_ai_pyramid/ax8850/smp``。两个设备由 zLLM 的 QEMU 补丁提供。
物理主板继续使用原有的设备树和内存配置。真实硬件需要匹配实物的总线、
中断、相机和传感器驱动。

Zephyr 从 ``zephyr/module.yml`` 发现主板、SoC、设备树、驱动的 Kconfig
和 CMake 文件。选择 ``ax650x_sim`` 后装入两个层次的配置。

* ``ax650x_sim.overlay`` 描述设备寄存器、中断、共享内存和相机 DMA 缓冲区。
* ``boards/m5stack_ai_pyramid_ax8850_smp.overlay`` 选择 QEMU 的串口与固件内存。
  其他板卡使用各自的配置文件。

独立构建
********

在 zLLM 根目录执行以下命令。准备好 Gait 的 West 工作区后，可以使用
Zephyr 自带的 Hello World 应用检查扩展板，构建过程不需要步态算法和动作轨迹。

.. code-block:: sh

   python3.12 demos/gait/demo.py --setup
   export ZLLM_ROOT="$PWD"
   export ZEPHYR_SDK_INSTALL_DIR="$HOME/.tools/zephyr-sdk-1.0.1"
   cd .walk-work
   source venv/bin/activate
   west build -b m5stack_ai_pyramid/ax8850/smp --shield ax650x_sim \
     -s zephyr-ws/zephyr/samples/hello_world -d build/ax650x_hello \
     -- -DZEPHYR_EXTRA_MODULES="$ZLLM_ROOT" -DCONFIG_VIDEO=y

查看 ``build/ax650x_hello/zephyr/zephyr.dts`` 中的
``zllm,ax650x-camera`` 和 ``zllm,ax650x-gateway``。
同一目录中的 ``.config`` 应启用 ``CONFIG_SHIELD_AX650X_SIM``、
``CONFIG_ZLLM_AX650X_GATEWAY`` 和 ``CONFIG_VIDEO_ZLLM_AX650X``。
在另一个构建目录省略 ``--shield ax650x_sim`` 时，两个虚拟设备都不会出现。

在同一工作区执行 ``west gait`` 可以启动使用这些外设的完整应用。

应用与硬件的接口
****************

应用通过 ``DT_CHOSEN(zephyr_camera)`` 选择相机，通过
``DT_ALIAS(sensor_gateway)`` 选择网关，并在使用前检查设备是否就绪。

* 相机驱动需要配置 ``CONFIG_VIDEO=y`` 并提供至少两个视频缓冲区描述符。
  ``ax650x_camera_start()`` 导入设备树指定的两块 DMA 内存并启动采集。
  线程用 ``video_dequeue()`` 领取图像，用 ``ax650x_camera_info()`` 取得曝光时间、
  帧号与错误计数，处理结束后调用 ``video_enqueue()`` 归还缓冲区。
* 网关驱动通过 ``ax650x_gateway_wait()`` 等待采样中断，
  ``ax650x_gateway_read()`` 读取原始传感器数据和 CAN 帧，
  ``ax650x_gateway_write()`` 提交待发送的帧。
  关节编号、方向、单位和命令编码由应用的通信模块负责。

驱动位于 ``src/drivers/ax650x``，设备树绑定分别位于 ``dts/bindings/video``
和 ``dts/bindings/misc``。步态选择通过 ``demos/gait/app/gait.h`` 的
``gait_request`` 表达。驱动不依赖策略类型，也不读取赛道布局。
