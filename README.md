# π0.5 × Franka · 语言指令驱动的抽屉收纳

给出「把笔放进抽屉」或「把胶带放进抽屉」的指令，同一个 π0.5 策略根据全局相机、腕部相机和机械臂状态，依次完成开抽屉、抓取、放入和关抽屉。

[![Franka 打开抽屉、抓取红笔、放入并关上抽屉的加速预览](docs/media/drawer-pen.gif)](docs/media/drawer-pen.mp4)

**[查看 83 秒真机视频 · 红笔任务](docs/media/drawer-pen.mp4)**　·　[复算开环结果](#离线复现)　·　[训练与部署](docs/workflow.md)　·　[评测明细](docs/evaluation.md)

## 从示教到真机执行

| 环节 | 实现 | 关键代码 |
| --- | --- | --- |
| 数据处理 | 68 条示教按回合划分。每个样本检查连续 16 步动作和 17 个观测端点，过滤无效帧、时间填充和未知夹爪标签。 | [窗口过滤](training/data_adapter/core.py) · [标签构造](training/binary_training_v1/labels.py) |
| 状态建模 | 在当前位姿和夹爪宽度之外，加入过去一帧的平移、相对旋转和宽度变化，让策略区分接近与离开物体的运动。 | [训练特征](training/history_experiment/features.py) · [部署输入](deployment/observation.py) |
| 模型微调 | 冻结视觉编码器和语言底座，在语言层的 126 个线性层上注入 rank 16 LoRA。全量训练动作专家主干、动作投影和时间 MLP。 | [参数选择](training/vlm_expert_full_v2r1/adaptation.py) · [训练循环](training/vlm_expert_full_v2r1/train.py) |
| 真机执行 | 将 16 × 7 的动作块依次还原成绝对位姿，转换工具坐标系，再按 24 Hz 调度。预取模式先累积所有增量，再跳过已过期的目标。 | [动作解码](deployment/timed_actions.py) · [TCP 转换](deployment/tool_frames.py) · [控制循环](deployment/run_sync_robot.py) |

## 两个实验发现

**加入历史信息，末端轨迹更准，夹爪宽度误差却增大了。** 在相同的 2,000 步训练预算和 190 个配对窗口上，10 维状态换成 17 维状态后，末端位置 RMSE 从 9.54 降至 8.61 mm，夹爪宽度 MAE 从 3.53 升至 3.99 mm。后续版本将夹爪目标改为「闭合保持」和「张开」两种模式，标签依据实测反馈事件生成。训练日程也有变化，两个版本的差异不能单独归因于标签。

**夹爪最容易在切换时出错。** 对 step 11400 的 186 个固定验证窗口逐步回放，178 个窗口内夹爪始终保持同一状态。单看整体准确率会高估策略在抓取和释放时的表现。

| 验证窗口 | 数量 | 位置 RMSE ↓ | 第 16 步位置误差 ↓ | 夹爪逐步准确率 ↑ |
| --- | ---: | ---: | ---: | ---: |
| 全部 | 186 | **6.174 mm** | 10.470 mm | **98.79%** |
| 笔 | 91 | 6.095 mm | 10.226 mm | 98.83% |
| 胶带 | 95 | 6.250 mm | 10.703 mm | 98.75% |
| 保持 | 178 | 6.328 mm | 10.728 mm | 99.72% |
| 切换 | 8 | 2.759 mm | 4.717 mm | **78.125%** |

以上是开环验证结果。真机视频展示一个回合，三段[实机日志](docs/evaluation.md)的推理延迟中位数在 286–288 ms 之间。完整任务成功率需要按独立回合统计。

## 离线复现

在项目根目录用 Python 3.10 或 3.11 运行。回放读取仓库内的[预测和参考轨迹](evaluation/data/openloop.npz)，只需要 CPU，无需模型权重、ROS 或机械臂。

```bash
python -m pip install -r requirements.txt
python -m evaluation.replay
python -m deployment.verify_scheduler
python -m unittest discover -s tests -v
python -m deployment.check_sync_bridge
```

- [开环回放](evaluation/replay.py)先用参考动作重建实测相对轨迹，检查增量定义和旋转乘法顺序，再计算预测误差。
- [调度仿真](deployment/verify_scheduler.py)模拟 320 ms 固定延迟，核对恒速轨迹的 111 个目标，首个目标之后没有缺失时隙。
- [控制接口测试](deployment/check_sync_bridge.py)用内存中的机器人和推理服务替身覆盖同步执行、预取和推理异常时的控制权释放。

另装 PyTorch 后，运行 `python training/vlm_expert_full_v2r1/test_scope.py` 检查 LoRA 梯度、参数冻结范围和权重恢复。

## 代码与依赖

[训练配置](training/vlm_expert_full_v2r1/config.example.json) · [实验记录](evaluation/data/experiments.json) · [接口记录](docs/robot-interface.md) · [源码摘要](docs/source-manifest.json)

训练基于 [OpenPI](https://github.com/Physical-Intelligence/openpi) 和 [LeRobot](https://github.com/huggingface/lerobot)。真机端使用 Franka FR3、Robotiq 2F-85 和双视角相机，通过已有的 ROS、OSC 和 Deoxys 控制服务执行。仓库提供训练与部署代码、脱敏回放数据和演示视频。完整训练和实机运行所需的示教数据、模型权重、设备配置与底层服务由运行环境提供。
