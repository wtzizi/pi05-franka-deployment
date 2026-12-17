# 从示教窗口到控制目标

## 1. 保留连续、可追溯的动作窗口

68 条示教按回合分到训练、验证、测试集，分别为 48、10、10 条。[读取器](../training/data_preparation/loader.py)用回合编号和原始帧号对照 LeRobot 数据与质量掩码。窗口从时刻 t 开始，包含 t 至 t+15 的动作，最后一个观测端点为 t+16。历史特征还依赖 t−1 到 t 的有效过渡。图像、状态或动作出现缺口时，移除跨越缺口的窗口。

[夹爪标签](../training/binary_training_v1/labels.py)来自审核过的反馈事件。连续有效段的初始宽度达到 75 mm 时标为张开，否则保持未知，直至段内出现完整事件。闭合事件从起点置 0，释放事件置 1。中断后重新判断，训练动作第七维取下一时刻的标签。原始遥操指令没有记录，遇到意图不明的重试回合 `wt_data_035` 时整条排除。

对照 step 11400 备份的 `binary_contract.json`，48 条训练和 10 条验证示教重建的 58 份标签摘要全部一致。过滤后有 104,984 个训练窗口和 24,157 个验证窗口。

## 2. 训练与选模

| 参数组 | 参数量 | 更新方式 |
| --- | ---: | --- |
| 视觉、语言底座及其余冻结参数 | 3,186,659,056 | 冻结 |
| VLM 语言层 LoRA | 19,611,648 | 18 层 × 7 个投影，rank 与 alpha 均为 16 |
| 动作专家主干、动作输入输出投影、时间 MLP | 430,098,464 | 全量更新 |

[训练循环](../training/vlm_expert_full_v2r1/train.py)使用单卡、batch 8、AdamW、峰值学习率 2e-5、500 步预热和 BF16 自动混合精度。模型宽度为 32，损失只对前 7 个物理动作维度求均值。每步检查两组可训练参数的梯度，保存时核对冻结权重摘要。

先用固定的 186 个验证窗口筛选候选权重，再将前 10 个候选放到 24,157 个验证窗口上评估。选中的 step 11400 平均七维损失为 0.080036。测试集未参与选模。[实验记录](../evaluation/data/experiments.json)包含候选结果和权重摘要。

## 3. 从模型输出到执行

[观测编码](../deployment/observation.py)把末端位置 3 维、旋转矩阵前两列 6 维、夹爪宽度 1 维，与过去一帧的位移 3 维、相对旋转向量 3 维、夹爪宽度变化 1 维拼接。推理时与两路 RGB 图像及指令一起送入模型，复用训练期归一化统计，采样 10 步后反归一化。

每一步按基坐标系累加位移，旋转增量左乘当前姿态。夹爪输出达到 0.5 时张开。切换工具中心点（TCP）时，先将实测位姿转到训练工具系，预测后再把绝对目标转回当前工具系。[工具变换](../deployment/tool_frames.py)保留了两套配置，采集期配置需与实际记录核对。

**为什么先积分，再丢弃过期目标？** 假设每步沿 X 轴前进 1 mm，24 Hz 下推理耗时 320 ms，第 1 至 7 个时隙已经过去。第 8 个目标应位于起点前方 8 mm。若先删掉前 7 个增量，得到的目标仅前进 1 mm。这个例子已写入[回归测试](../tests/test_policy.py)。

同步模式从动作块开头执行，默认每次取 8 步。预取模式在执行当前块时并行请求下一块，按观测时间跳过过期目标。控制端对参考位姿做速度和加速度限制，检查跟踪偏差并在退出时释放控制权。[调度仿真](../deployment/verify_scheduler.py)单独测试队列在恒速输入下的行为。

## 4. 复现环境

- 离线回放与接口测试按[首页](../README.md#离线复现)运行。接口测试使用替身，直接运行真机程序仍依赖实验室服务。
- 训练需要 Python 3.11、CUDA 版 PyTorch、Transformers 4.53.2、safetensors 及上游依赖。将 OpenPI 和 LeRobot 分别置于 `training/data_adapter/vendor/openpi` 和 `training/data_adapter/vendor/lerobot`，版本由 [core.py](../training/data_adapter/core.py) 中的两个提交号锁定。
- [配置示例](../training/vlm_expert_full_v2r1/config.example.json)中的路径相对于启动目录。需提供转换后的基础权重、通过验收的 LeRobot 数据、历史与二值实验的索引、归一化统计、标签及校验文件。训练入口为 `python training/vlm_expert_full_v2r1/train.py --config training/vlm_expert_full_v2r1/config.example.json`。
- 部署入口 [LocalPolicy](../deployment/policy_runtime.py) 按原运行时布局查找 `project/` 下的训练模块、`checkpoints/pi05_base_pytorch/` 和 `experiments/vlm_lora_expert_full_b8_v2r1/run/step_00011400/`。网络地址为示例值。
- [源码摘要](source-manifest.json)中 `source_sha256` 对应原始备份，`export_sha256` 对应当前整理版。公开副本含模块拆分、路径调整及离线测试，严格校验源码的断点续训需要匹配原训练版本。
