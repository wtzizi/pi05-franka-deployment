# π0.5 真机部署：复用遥操控制接口

## 1. 本次交付与当前状态

新增接口：`/opt/robot-workspace/wt/teleop_model_interface.py`。
本说明根据本机实际源码编写，原 reactive_diffusion_policy、deoxys_control、RT 源码均未修改。
后台模型推理已经关闭。本次没有启动推理、接管控制权或发送运动。
本接口复用已有控制服务，不是已完成验收的四进程部署系统。250 ms 看门狗反复退出的问题仍待定位，不能据此直接开始一分钟任务。

## 2. 遥操脚本究竟做了什么

读取的入口是 `/opt/robot-workspace/reactive_diffusion_policy/tools/start_teleop_collection.sh`。
它在 tmux 会话 rdp_collection 中启动三个窗口区域：

| 区域 | 程序 | 作用 |
|---|---|---|
| Camera / Sensors | camera_node_launcher.py | 按配置启动全局、腕部和可选触觉相机 |
| Teleop / Franka | teleop.py | 启动 FrankaServer、Quest 遥操及 ROS 机器人状态发布 |
| Recorder / 24 Hz | record_data.py | 等待服务就绪，按 24 Hz 采样记录 |

该脚本不启动 RT 机机械臂与夹爪服务。记录器的 24 Hz 不是 Franka 底层伺服频率。
默认全局相机必须通过参数选择，腕部默认 d405，控制后端默认 osc。--vision-only 会关闭触觉采集。
当前相机为 D435i EXTERNAL_CAMERA_SERIAL、D405 WRIST_CAMERA_SERIAL。

控制调用链为：

Quest → TeleopServer.send_left_arm_waypoint → POST /move_tcp/left → FrankaServer 轨迹插值 → process_commands 持续 OSC_POSE → FrankaInterface → ZMQ → RT Deoxys → Franka。

实测源码中目标减当前 TCP 得到平移误差；姿态误差为 R_target × R_current⁻¹ 的旋转向量。
FrankaServer 会补偿 FrankaInterface 的 action_scale，模型接口不要再次乘除该比例。
服务端以 60 Hz 为目标频率发送；这不保证实际最大间隔满足要求，必须测量。RT 的接收策略频率、插值频率和机器人内环是其他层级。

## 3. 模型应替换哪一部分

替换 Quest 生成目标的部分，保留后面的 FrankaServer 插值、OSC、ZMQ 和 RT 保护链。
模型通过已有 ModelRobotClient 接入，不在模型进程创建第二个机械臂 ZMQ 发布器。
模型请求必须携带 source=model 和服务端分配的 control_token，避免与 Quest 同时控制。

| HTTP 接口 | 功能 |
|---|---|
| GET /control_status | 检查后端、反馈、控制 epoch、发送状态 |
| GET /get_current_robot_states | 读取实测 leftRobotTCP 等状态 |
| POST /control/claim | 获取模型控制租约 |
| POST /control/heartbeat | 续租；本接口每约 100 ms 执行一次 |
| POST /move_tcp/left | 提交绝对 TCP 目标和插值时长 |
| POST /move_gripper/left | 提交夹爪开口宽度、速度 |
| POST /control/release | 释放模型控制权 |

租约心跳不是 OSC 指令，不能代替 60 Hz 发送，更不能保证 RT 不退出。

## 4. 数据、坐标和单位约定

机械臂目标为 `[x,y,z,qw,qx,qy,qz]`，位置单位米，四元数顺序 wxyz，姿态描述当前工具相对于机器人基座的方向。这里的 TCP 是配置工具点，不应未经核对就称为法兰。
模型输出按现有 checkpoint 合约为 16×7：每一步 `[dx,dy,dz,rx,ry,rz,g]`。
平移为基座系顺序增量，旋转采用左乘旋转向量：pᵢ₊₁=pᵢ+dpᵢ，Rᵢ₊₁=Exp(drᵢ)Rᵢ。g≥0.5 表示张开。
必须先累积成绝对目标，再交给遥操服务；不能把增量直接填到 target_tcp，也不能在保持时反复累积同一增量。

模型输入状态为 17 维，已有 observation.py 构造该状态，不能直接用七维关节角替代。
训练频率 24 Hz，16 步覆盖约 667 ms。约 3 Hz 是推理吞吐量估计，不是机械臂指令频率。

实际夹爪为 Robotiq 2F-85。物理夹爪相同不代表训练 TCP 配置相同：

- training_tcp=2f85：训练使用当前工具定义，不转换。
- training_tcp=legacy-hand：训练使用历史 Franka Hand 工具定义，复用 tool_frames.py 转换。

历史训练 TCP 仍需用数据或采集配置确认，不能凭“采集时也是这个夹爪”推断。
接口 begin() 会检查当前工具变换与本项目预期的 2F85 定义一致；它不会修改网页或 RT 工具参数。
夹爪的 0.08 m 是项目已有张开指令；不应将型号中的 85 直接作为接口参数。夹爪动作应按模式变化触发，不能每个控制周期重复开合。

## 5. 新接口怎么使用

先进行只读检查，这条命令不启动模型、不 claim、不运动：

```bash
/opt/robot-workspace/reactive_diffusion_policy/rdp_venv/bin/python \
  /opt/robot-workspace/wt/teleop_model_interface.py
```

模型调度模块的调用约定如下。以下代码属于真正运动接口示意，当前不要直接运行：

```python
from teleop_model_interface import TeleopModelInterface, decode_prediction
# state17/actions 由观测和模型模块提供；训练 TCP 必须先核实。
targets = decode_prediction(state17, actions, training_tcp='2f85')
bridge = TeleopModelInterface()
try:
    bridge.begin()  # 显式接管模型控制；先检查反馈、工具定义和 OSC 状态。
    # 调度器按 24 Hz 选择当前有效目标，处理速度、加速度及连续性后再提交。
    # bridge.send_target(limited_pose, valid_until=deadline_monotonic)
finally:
    bridge.close()
```

decode_prediction 只解码，不发送。send_target 接收当前 2F85 TCP 的绝对目标；valid_until 是本机 monotonic 时钟的截止时间，不能用 Unix 时间。
新增接口检查有效期、有限数值、四元数、反馈、epoch、5 mm 跟踪偏差和 0.05 rad 姿态偏差。5 mm 是单次目标相对实测的偏差上限，不是任务空间边界，也不替代限速。
它不自动限速、不自动运行整段轨迹、不自动回原位、不自动恢复 RT、不自动开合夹爪。原始模型解码目标应先经过调度器，不能直接批量发送。
异常会停止本接口续租，并尝试释放模型控制；释放失败依靠现有租约和 RT 保护收敛，不能称为已验证的硬件急停。

已有 `/opt/robot-workspace/wt/start_sync.sh` 和 run_sync_robot.py 是此前同步试验入口，本次没有改写为四个模块，也没有启动。不要把它当成新的独立调度器。

## 6. 四模块的实施边界

| 模块 | 目标节奏 | 进程边界与要求 |
|---|---|---|
| 观测 | 24 Hz | 双图像、状态、时间戳、编号，原子更新最新缓存 |
| π0.5 推理 | 约 3 Hz | 独立进程，输出 16 步及输入观测编号和时间 |
| 调度 | 24 Hz | 独立进程，解码、TCP 转换、时间对齐、连续性和限速，输出最新有效绝对目标 |
| OSC | 60 Hz | 独立于推理；保留原服务端控制计算和 RT 保护语义 |

原遥操服务已经有独立于模型进程的 OSC 线程，但仍与 HTTP 服务等共享进程；当前不能宣称“已经完成四进程隔离”或“334 ms 推理必然是所有超时的原因”。
复用原服务与四进程设计并不冲突：先把本接口作为调度→服务端边界，再在 wt 中封装/隔离发送进程，验证行为等价。当前不另起第二个发送器。
目标快照要包含 sequence、epoch、生成时间、valid_until、绝对 pose、模式；禁止通过可能长时间阻塞的队列等候模型。
正常推理等待只允许在规定期限内、反馈新鲜且跟踪正常时维持上一绝对目标。目标过期或故障必须退出正常运动路径，禁止盲发旧指令维持看门狗。

## 7. 看门狗问题与下一步验收

此前 RT 日志最后有效指令与退出间隔约 287 ms。关闭模型后仍有退出记录，说明还需检查原服务线程、双向网络与 RT 接收路径。
本次接口接入不会自动消除这一问题，250 ms 看门狗保持不变。

实施顺序：

1. 保持模型关闭，记录原 OSC 发送完成时刻、RT 收到有效指令时刻、反馈收到/推进时刻，定位空档所在侧。
2. 在 wt 中实施发送隔离或针对性修复；原项目只读，单一 ZMQ 发送者，不放宽看门狗、不忽略反馈过期。
3. 先做无模型保持测试，核验最大指令间隔、反馈新鲜度、epoch、关节与 TCP 漂移。
4. 加入独立模型推理，仍只保持，验证推理耗时期间发送连续性。
5. 验证目标过期、推理停止、反馈中断、跟踪超差时正确退出，不自动续接旧轨迹。
6. 上述通过后再做小幅运动验收，最后进行胶带入抽屉任务。

验收记录必须报告最大间隔、超时次数和停止原因，不能仅报告平均 60 Hz；HTTP 请求成功也不等于机械臂实际移动。

## 8. 遥操采集入口与重复启动

师姐的原入口示例（需要真实 Quest IP，不能照抄占位符）：

```bash
/opt/robot-workspace/reactive_diffusion_policy/tools/start_teleop_collection.sh \
  --quest-ip <Quest实际IP> --global-camera d435i --wrist-camera d405 --vision-only
```

这是采集/遥操模式，会启动 Quest 相关服务，不是模型推理启动命令。当前已经存在 wt_fr3_comm 和 wt_fr3_cameras，不要同时启动这个完整入口；原脚本也会拒绝重复相机/teleop/record_data 进程。切换运行模式应先有序停止对应服务并确认 RT 状态，不要修改原脚本去绕过重复检测。

## 参数上限更新

start_sync.sh / run_sync_robot.py 已取消 duration 的 60 秒上限和 speed-mm-s 的 10 mm/s 上限；仍要求有限正数，默认值仍是 10 秒、10 mm/s。观测采集时长自动采用任务时长加 45 秒。加速度、角速度、跟踪偏差、起点位移范围和 RT 看门狗保护保持原设置。速度参数是调度目标上限，不保证实际速度；取消参数上限不代表硬件能力无限。后台模型服务的内存和 CPU 限制与运动参数无关，保持原设置。

## 完整轨迹试验参数更新（以本节为准）

run_sync_robot.py 已取消相对初始位置的目标 20 mm / 实测 25 mm 范围退出条件。默认平移速度上限改为 20 mm/s、加速度 40 mm/s²；pose_slew.py 内部残留的 10 mm/s 和 20 mm/s² 固定上限已同步取消。命令行加速度范围当前为 (0,40] mm/s²，角速度设置不变。仍保留 5 mm 跟踪偏差、0.05 rad 姿态偏差、反馈检查、控制租约和 RT 看门狗。未修改原遥操或 RT 代码。

完整任务调用示例（实际下发机械臂及夹爪指令，必须事先核实训练 TCP）：

```bash
bash /opt/robot-workspace/wt/start_sync.sh --execute --gripper --duration 90 --chunk-size 8 --speed-mm-s 20 --accel-mm-s2 40
```

这只是取消试验行程约束后的运行入口，不代表任务成功或 TCP 假设已验证。调度仍为同步推理后执行一段动作，实际速度不会恒定等于上限。Ctrl+C 退出任务并尝试释放控制；现场异常使用实体停止装置。

## 手动结束的连续模式

start_sync.sh --duration 0 表示取消总运行时长，观测采集同步持续；不是自动成功检测。Ctrl+C 停止模型任务并尝试释放控制权，原 OSC 服务仍运行并保持。反馈、跟踪与租约保护仍可提前终止任务。长时间运行日志暂存在内存、退出时写盘，不建议无人值守无限运行。

## 延迟优化更新（本节覆盖此前同步模式说明）

所有变更仅在 wt；原遥操 FrankaServer、OSC 和 RT 完全复用。后台模型服务无需因本次调度代码修改而重启。没有自动运行真机。

- `--target-duration-s`：服务端目标插值时长，默认从固定 0.15 改为 0.08 秒；范围 [1/60,0.5]。
- `--response-gain`：平移误差到期望速度的系数，默认从 2 改为 4/s，可设 (0,8]。加速度、速度限制仍执行，旋转响应不变。
- `--overlap-inference`：显式启用单工作线程预取；执行本段目标时用新观测启动下一次模型请求。仅一个模型请求在途，不创建第二个模型或 ZMQ 发送器。不加此参数仍为原同步方式。
- 预取模式按观测缓存的 captured_monotonic 时间剔除已过期动作槽，再执行剩余部分；16 步全部过期立即退出。该时间是缓存写入时刻，包含观测采集传递误差，尚非硬实时对齐。日志会记录 first_action/skipped_steps/observation_age_ms，不能再要求所有预测从第 0 步执行。
- 下一段推理未及时返回时，不发送新模型目标，原控制服务继续处理已有目标；观测等待上限 1 秒，模型 HTTP 超时 1 秒，过期预测退出。反馈和租约线程继续检查状态；未更改机器人 HTTP 的 0.2 秒超时或 RT 250 ms 看门狗。此优化不等于修复之前的偶发 HTTP/反馈空档。

离线检查：原同步回归通过；模拟 290 ms 推理时，目标间隔95%分位约339 ms→42 ms；原插值器10 mm/s匀速目标模拟中，平均滞后1.333→0.633 mm；5 mm 阶跃参考进入0.5 mm误差带耗时1.208→0.708秒。以上均为软件仿真，不代表真机已经验证。详见 logs/离线提速比较.txt 和 check_speed_pipeline.py。

首次真机应先短时比较：

```bash
WT_TASK=tape bash /opt/robot-workspace/wt/start_sync.sh \
  --execute --gripper --duration 5 --chunk-size 8 \
  --overlap-inference --target-duration-s 0.08 --response-gain 4 \
  --speed-mm-s 20 --accel-mm-s2 40
```

确认反馈与跟踪正常后可将 duration 改为 0 手动结束。仍须预先核实并设置 WT_TRAINING_TCP；新模式改变闭环时序，原训练TCP假设不会因此得到验证。出现反馈异常、跟踪超差、过期预测时退出，不自动续跑。Ctrl+C 停止模型目标并释放控制权，不是硬件急停，也不会自动回位。

## 跟踪阈值更新

按用户要求，当前运行入口 run_sync_robot.py 的平移目标与实测 TCP 跟踪偏差阈值由 5 mm 调整为 15 mm（本节覆盖上文旧值）。旋转阈值、反馈检查和 RT 250 ms 看门狗保持不变。该调整允许更大的位置偏差，不代表实际跟踪性能改善；没有自动启动运动。独立适配器 teleop_model_interface.py 未参与当前启动链路，其阈值未改。
