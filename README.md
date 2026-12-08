# π0.5 训练与 Franka FR3 真机部署

本项目展示从 π0.5 参数高效适配到真实机器人模型接入的关键工程代码。代码来自实际训练项目及真机部署备份，按训练到部署的链路组织；它是代码与工程经验展示，不是开箱即用的完整训练或机器人控制发行包。

## 建议阅读顺序

1. `training/vlm_expert_full_v2r1/adaptation.py`：VLM 语言层 LoRA 与动作专家全量训练的参数选择、冻结检查及权重恢复。
2. `training/vlm_expert_full_v2r1/train.py`：训练合约、固定验证集、学习率、checkpoint 与恢复一致性。
3. `deployment/observation.py` 与 `training/history_experiment/features.py`：历史信息和 17 维状态的构造。
4. `deployment/policy_runtime.py`：基础权重和微调参数共同恢复，复用训练变换与归一化统计，输出检查。
5. `deployment/timed_actions.py`、`tool_frames.py`：动作增量到绝对位姿、训练工具与当前工具的坐标变换。
6. `deployment/run_sync_robot.py` 与 `pose_slew.py`：新鲜观测、动作块调度、平滑参考、控制租约和失败释放。
7. [真机复盘](docs/deployment-retrospective.md)：问题现象、实验边界与后续改进。

## 训练部分

选取版本为 `vlm_expert_full_v2r1`。代码约束单 GPU、物理 batch size 8、梯度累积 1、动作 horizon 16、有效动作维度 7。训练脚本的计划步数不能用来证明实际完成的步数。

适配策略为冻结视觉部分，在 VLM 语言模型的注意力和 MLP 线性层注入 rank=16、alpha=16 的 LoRA，并训练动作专家、动作投影及时间 MLP。代码断言语言层目标数量为 126，检查参数冻结状态，使用 FP32 可训练参数和 BF16 autocast。

恢复时检查基础权重、归一化统计和数据合约的 SHA256；保存参数清单和代码摘要，减少训练与部署配置漂移。部署代码固定使用 step 11400 的微调权重；本仓库不含基础权重、微调权重、训练数据或完整训练日志。

## 与已训练模型的对应关系

部署入口固定加载 `vlm_lora_expert_full_b8_v2r1/run/step_00011400`，并检查微调权重 SHA256。已将本仓库 12 个训练源码的原始摘要与该 checkpoint 的 `assets/code_snapshot.json` 逐一核对，全部一致；公开副本做过路径和设备信息脱敏。

上传的是这一版本的训练、恢复和部署源码，不包含已训练的参数文件。加载模型仍需基础权重、step 11400 微调权重及对应 assets；仓库为核心源码整理，尚未包含完整复现依赖。

## 真机部分

硬件记录为 Franka FR3、Robotiq 2F-85、全局与腕部 RealSense 相机。模型读取双图、任务文本以及两帧构造的 17 维状态，输出 16×7 动作。

```text
双相机 + 实测状态 + 任务文本
  → 训练一致的变换 / π0.5 推理 / 反归一化
  → 顺序动作解码 / TCP 转换 / 目标平滑与调度
  → 复用的 ModelRobotClient / HTTP / OSC / RT Deoxys
  → Franka FR3
```

本项目展示模型接入与调度层。底层遥操、OSC 和 RT 控制栈为既有依赖，不属于本选集新增实现。

复盘记录已打通只读推理和真实短程、连续运动；**未完成“打开抽屉、放入胶带、关闭抽屉”的完整任务成功验收**。训练时 TCP 配置仍需追溯，不能把当前工具定义直接认定为训练工具定义。离线回归、短程运动和完整任务成功分别需要独立证据。

## 代码边界与运行条件

- `training/` 是精选源码，保留原模块结构；缺少完整数据管线、第三方 vendor、配置和实验资产，不提供一条命令复现训练的承诺。
- `deployment/` 需要 OpenPI、训练项目完整运行时、ROS/相机观测节点，以及已有机器人客户端和控制服务。`policy_runtime.py` 中的 checkpoint 路径对应原运行时目录布局。
- 网络地址已替换为文档示例地址，机器目录和相机序列号已脱敏；不能直接用于真机连接。未包含自动启动机器人运动的脚本。
- 当前 `run_sync_robot.py` 支持同步和可选推理预取。代码默认平移速度 20 mm/s、加速度 40 mm/s²，`duration=0` 表示持续到终止信号；不要套用早期说明中的 10 mm/s 或 60 秒上限。
- `check_sync_bridge.py` 是原项目离线回归脚本，仍需机器人客户端模块才能导入；收录不代表已在本环境执行通过。

[技术概览](docs/technical-overview.md) · [原接口说明（脱敏）](docs/robot-interface.md) · [导出来源摘要](docs/source-manifest.json)

## 来源与归属

本项目源码整理自实际训练与部署备份。原训练 README 包含早期预检状态，不能覆盖后续 checkpoint 和部署记录；因此本说明只陈述可由所选代码和复盘支持的结论。源文件和导出文件 SHA256 记录在 manifest 中；导出修改限于目录、网络地址和设备标识脱敏。

第三方模型、OpenPI、LeRobot、Deoxys 与既有遥操代码的权利和许可归各自权利人。本选集未打包它们，也未为来源尚待确认的代码添加新的开源许可证。
