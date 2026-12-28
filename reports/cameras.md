# Sim V0.1 附录　三路相机、末端坐标与在线控制时钟

## 1　目的

确定桌面双臂积木、水果、按钮三项任务在视频、仿真在线接口与真机提交接口之间需要保留的参数。下文分开列出公开配置、按公式推导的数值及待标定项。分辨率统一写为宽 × 高。

## 2　整体结论

**同为三路图像和双臂 14 维末端输入，不能直接共用相机标定与动作时钟。** A10 三任务 1,589 条非盲测真机轨迹的前视均为 1280×720，双腕为 640×480。官方数据卡和元数据将真机前视也列为 640×480，与实际视频流不一致。旧版仿真三路均为 640×480。更新后的仿真示范及官方桌面双臂环境前视为 1280×720，双腕为 640×480。官方数据卡标注示范为 20 Hz，固定版本官方仿真环境每秒推进 30 个控制步。前视仿真焦距可由配置推得，真机焦距、手眼关系和夹爪物理开距不能从这组参数确定。

## 3　实验方法

核对 [论文 v2 §3.1](https://arxiv.org/html/2603.28545v2#S3.SS1)、[官方数据卡](https://huggingface.co/datasets/ManipArena/maniparena-dataset)、[真机提交模板](https://github.com/maniparena/maniparena-repo/blob/63f0b65119899fbacbe8bb0a7b92a8c335b13e7b/README.md#L187-L238)，再沿以下固定源码版本检查环境构造、传感器、策略请求、动作解码与执行步长。

| 组件 | 核对版本 | 证据范围 |
|---|---|---|
| [ManipArena-Sim](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/install.sh#L173-L246) | `8b1b53ddeec188da527e8004b0ecc9745b6469fb` | `bimanual` 评测入口、H 型机器人、相机与客户端 |
| [IsaacLab-Arena](https://github.com/isaac-sim/IsaacLab-Arena/blob/4ae48634957e559008666621945b0bb1b5315519/isaaclab_arena/environments/arena_env_builder.py#L333-L366) | `4ae48634957e559008666621945b0bb1b5315519` | 构造器使用的环境配置 |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab/blob/af1bab4dc173ba69b08fab779c14ead61d13fd33/source/isaaclab/isaaclab/envs/manager_based_env.py#L277-L292) | `af1bab4dc173ba69b08fab779c14ead61d13fd33` | 步长、相机坐标约定、内参计算 |

本附录核查源码、文档及 A10 只读资产。数值推导均可从所引源码独立复算。另对照了三路视频逐轨核查记录（本地生成的 `data/v01/episodes.csv`）与视频流尺寸统计（本地生成的 `data/v01/metrics.json`）。本附录未启动仿真、未采集新的真机图像，不把配置频率当作实测帧到达率。

## 4　结果

### 4.1　三路图像的来源与编码

[数据卡的视图定义](https://huggingface.co/datasets/ManipArena/maniparena-dataset#camera-views)、[仿真相机配置](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/embodiment/robots/bimanual.py#L191-L230) 和 [策略封包](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/policy/robot_policy.py#L250-L309) 给出以下映射。视频键省略前缀 `observation.images.`。

| 视图 | 视频键 | 仿真观测 → 请求键 | A10 真机视频实测 | 更新后仿真视频及在线配置 |
|---|---|---|---:|---:|
| 前视 | `faceImg` | `head_cam` → `camera_front` | 1280×720 | 1280×720 |
| 左腕 | `leftImg` | `left_wrist_cam` → `camera_left` | 640×480 | 640×480 |
| 右腕 | `rightImg` | `right_wrist_cam` → `camera_right` | 640×480 | 640×480 |

- **公开配置。** 传感器输出 RGB，三路的 `update_period` 均为 0.0333 秒，裁剪范围均设为 0.03 至 100000。[观测项](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/embodiment/robots/bimanual.py#L299-L311) 关闭图像归一化和观测扰动。没有在这三个输出中提供深度。
- **仿真传输。** [客户端](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/policy/robot_policy.py#L141-L155) 将非 uint8 的图像按最大值是否不超过 1 决定是否乘 255，再截断并转 uint8。RGB 转 BGR 后由 OpenCV 以质量 95 编码 JPEG，转 Base64 传输。四维批次只取槽位 0。该路径未执行裁剪或缩放，声明的 `target_image_size` 没有在编码前被调用。真机模板要求 Base64 JPEG，真机实际编码质量与图像到达延时仍需单独核实。
- **迁移含义。** 输出统一为 640×480 时，前视可等比缩至 640×360，上下各补 60 像素，记录有效区域并剔除补边对颜色统计的影响。该处理只保留原视场及长宽比，不能消除两台相机的视角差。

### 4.2　内参与外参

**前视仿真配置。** [Head_Camera](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/embodiment/robots/bimanual.py#L211-L229) 采用针孔模型，焦距参数 2.97，水平及垂直孔径参数分别为 5.54 和 3.09。相对父节点 Robot 的位置为 (0.084, 0, 0.517) m，旋转四元数按 xyzw 顺序为 (0.21263, −0.21263, −0.67438, 0.67438)。[OpenGL 相机坐标](https://github.com/isaac-sim/IsaacLab/blob/af1bab4dc173ba69b08fab779c14ead61d13fd33/source/isaaclab/isaaclab/sensors/camera/camera_cfg.py#L40-L65) 朝 −Z 看、+Y 朝上。转换到 +Z 朝前、+Y 朝下的光学坐标时须翻转 Y、Z 两轴。机器人根节点的[初始配置](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/embodiment/robots/bimanual.py#L144-L177) 为 (−0.32165, −0.25918, −0.23) m、单位旋转。

**按固定源码推导。** [Isaac Lab 相机代码](https://github.com/isaac-sim/IsaacLab/blob/af1bab4dc173ba69b08fab779c14ead61d13fd33/source/isaaclab/isaaclab/sensors/camera/camera.py#L645-L666) 在该内参路径中令 fy = fx，忽略垂直孔径与偏移。由此得到前视的名义参数，未用实体标定板验证。

| 条件 | fx、fy（像素） | cx、cy（像素） | 推导 |
|---|---:|---:|---|
| 原生 1280×720 | 686.21、686.21 | 640、360 | fx = 1280 × 2.97 / 5.54，主点位于图像中心 |
| 等比缩放并上下补边至 640×480 | 343.10、343.10 | 320、240 | 尺度 0.5，纵向再平移 60 像素，按连续像素坐标计算 |

原生针孔名义水平视场约 86.01°、垂直约 55.36°。若根节点直接使用上列初始位姿且未被覆盖，头相机在单环境局部坐标的位置为 (−0.23765, −0.25918, 0.287) m。实际投影应以运行时父子变换、图像裁剪和像素中心约定复核。

**腕部仿真配置。** 双腕分别挂在 `left_arm_gripper_camera_color_frame`、`right_arm_gripper_camera_color_frame` 下。配置类名包含 OpenCV 鱼眼，但 [更新函数](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/embodiment/sensors/update_camera.py#L22-L48) 只在 fx、fy、cx、cy、畸变系数及宽高都提供时写入鱼眼参数。[类默认值](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/embodiment/sensors/update_camera.py#L105-L121) 为空，双腕实例仅传入裁剪范围。因此不能凭类名推定两腕具有相同鱼眼畸变，也不能从 640×480 确定焦距。本轮另从 A10 读取 [H 型机器人 USD](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/assets/bimanual_robot/bimanual_robot_H.usd) 中的相机节点。

**实测资产元数据。** A10 的 USD 读取结果（本地生成的 `data/v01/usd.json`） 表明，左右腕预置节点均声明 OpenCV Fisheye 模型，分辨率 640×480，参数分别如下。内参以像素为单位。

| 腕部 | fx | fy | cx | cy | k₁ | k₂ | k₃ | k₄ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 左 | 281.410004 | 281.677856 | 326.813629 | 255.397202 | −0.000852417 | 0.008730624 | −0.016219441 | 0.006938910 |
| 右 | 284.087555 | 283.379608 | 338.930939 | 252.222763 | −0.00819 | 0.01225 | −0.02117 | 0.00825 |

两相机 prim 相对各自 `gripper_camera_color_frame` 的局部平移均为零，局部四元数按 **wxyz** 顺序约为 (0, 1, 0, 0)，换成上文的 xyzw 为 (1, 0, 0, 0)。该局部变换仅覆盖相机与直接父节点之间的一段。还需组合父节点到夹爪基座的变换才能进行手眼投影。上述数值来自静态 USD 属性，需另查实际渲染器是否启用了对应镜头模型，不能直接用作真机标定。

**真机已知与未知。** 论文及数据卡明确桌面平台为头部加双腕三路、固定照明和场景布置、20 Hz。两份来源未给出三路完整内参矩阵、畸变参数、相机相对基座或夹爪的数值外参、曝光与跨路同步残差。真机腕相机随手臂运动，需要区分静态手眼变换与随时间变化的相机世界位姿。

### 4.3　末端参考系和夹爪

| 层次 | 官方配置或接口约定 | 迁移注意事项 |
|---|---|---|
| 真机示范与提交 | [真机数据定义](https://github.com/maniparena/maniparena-repo/blob/63f0b65119899fbacbe8bb0a7b92a8c335b13e7b/README.md#L103-L143) 规定 +X 向前、+Y 向左、+Z 向上。前 14 维为左、右两臂各 XYZ、RPY、夹爪。[在线模板](https://github.com/maniparena/maniparena-repo/blob/63f0b65119899fbacbe8bb0a7b92a8c335b13e7b/README.md#L187-L229) 分别支持末端与关节两种输出。 | 不能从轴方向推出两臂零点、工具中心点或 RPY 的完整传感器约定。真机在线示例未携带完整 56 维关节电流等信号。 |
| 仿真原始观测 | [末端读数](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/embodiment/robots/bimanual.py#L74-L133) 为各臂 `gripper_base_link` 的世界位置减当前环境原点、XYZ 欧拉角和实测夹爪关节值。[关节观测项](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/embodiment/robots/bimanual.py#L281-L295) 单独读取相对默认状态的关节量。 | 末端位置指夹爪基座。接触中心相对基座的工具偏移需单独标定，不能直接把位置当成指尖。 |
| 仿真在线请求 | [默认客户端](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/policy/robot_policy.py#L197-L248) 以每臂参考姿态计算 p − p₀、R·R₀⁻¹，旋转经 SciPy 小写 xyz 约定处理，夹爪保持原值。部分复位后首次请求可能沿用缓存的默认参考。 | 平移差仍沿原坐标轴表示。记录各回合参考位姿、是否缓存和归一化开关，只在一处转换。 |
| 仿真在线执行 | [响应解码](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/policy/robot_policy.py#L438-L503) 反归一化后加环境原点，再由根位姿换到机器人坐标。每臂位置 3、四元数 xyzw 4、夹爪 1，双臂内部共 16 维。[控制器](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/embodiment/robots/bimanual.py#L232-L262) 为绝对位姿阻尼最小二乘逆运动学。 | 14 维通信量与 16 维仿真内部量不能按相同下标解释。 |
| H 型夹爪 | [默认 H 型关节限幅](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/embodiment/robots/bimanual.py#L41-L71) 为全闭 0、全开 5.717175，减小表示闭合。作用在绝对关节命令，比例 1、偏置 0。 | 另一套二值关节控制使用 5.0 打开，SDK G 型为 1.89。三者及项目已有经验工作点不可互换。H 型名义值没有给出真实指间毫米数，也不能直接推出真机闭合方向。 |

### 4.4　为什么官方示范为 20 Hz，而桌面在线仿真控制为 30 Hz

| 时钟 | 数值 | 证据 |
|---|---:|---|
| 录制示范 | 20 Hz | [数据卡](https://huggingface.co/datasets/ManipArena/maniparena-dataset#recording-frequency) 给出的记录口径。每个本地版本仍以文件时间戳为准。 |
| 物理积分 | 120 Hz | [场景默认参数](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/environment/scene_builder.py#L268-L280) 传给 [bimanual 评测构造器](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/environment/builder.py#L570-L601)，[渲染设置函数](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/environment/render_settings.py#L83-L100) 写入 dt = 1/120 秒。 |
| 渲染配置 | 每 2 个物理步，名义 60 Hz | 同一路径设置 render_interval = 2。渲染调用次数与相机读数更新次数分开统计。 |
| 环境控制 | 30 Hz | [Arena 环境默认 decimation = 4](https://github.com/isaac-sim/IsaacLab-Arena/blob/4ae48634957e559008666621945b0bb1b5315519/isaaclab_arena/environments/isaaclab_arena_manager_based_env_cfg.py#L78-L99)，[Isaac Lab 的 step_dt](https://github.com/isaac-sim/IsaacLab/blob/af1bab4dc173ba69b08fab779c14ead61d13fd33/source/isaaclab/isaaclab/envs/manager_based_env.py#L282-L292) 为 dt × decimation = 1/30 秒。 |
| 传感器更新 | 约 30 Hz | 配置 0.0333 秒。有效观测还取决于传感器刷新、策略请求与仿真步对齐。 |
| 评测导出 | 可能标成 60 Hz | [评测构造器](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/environment/builder.py#L617-L627) 传入的 [dataset_fps_from_scene](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/loops/dataset_export.py#L336-L341) 为 120 / 2。此处使用渲染间隔，不能据此推得控制频率，也不能据此改写已发布示范的时间戳。 |

**策略请求频率另算。** [示例配置](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/configs/eval/robot.yaml#L8-L17) 指定 `action_horizon=32`、`action_chunk_length=16`、`interpolation_multiplier=2`。[响应路径](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/policy/robot_policy.py#L438-L514) 将短序列末行重复到 32 行，在转成 16 维后逐列线性插值至 64 行。[消费路径](https://github.com/maniparena/maniparena-sim/blob/8b1b53ddeec188da527e8004b0ecc9745b6469fb/src/maniparena_sim/policy/robot_policy.py#L88-L112) 每步取一行，耗完整包才重新请求，未用 `action_chunk_length` 截为 16 行。正常无中断时相邻请求因此可相隔 64 / 30 ≈ 2.13 秒的仿真时间。该线性插值也作用于四元数分量，不等同于球面插值。

## 5　问题分析

- **推断。** 20 Hz 的五步预测覆盖 250 ms，30 Hz 的五步执行覆盖约 166.7 ms。若把同一五步原样快速播放，名义平均速度放大至 1.5 倍。若只发五步却沿用上文默认配置，末行补齐又会推迟下一次观测反馈。
- **待验证。** 头部前视存在长宽比变化，腕部鱼眼参数是否在渲染时生效尚需核验。仅凭直方图或归一化图像中心位置无法分离视场变化、姿态偏移与光照造成的视觉差异。
- **待验证。** 模拟相机更新周期、图像时间戳间隔、推理耗时和真实网络往返延迟是四个量，不能用配置中的单个频率替代。

## 6　下一步计划

1. 在独立实验目录记录三路相机的运行时内外参、镜头模型、帧号及时间戳，标明相对坐标系。测量每路重投影误差及缺帧率。真机缺少标定时只报告图像平面统计，保留未知项。
2. 通过 [离线适配器](adapter.md) 在预测包内按目标时刻重采样，旋转采用球面插值。若采用每五个仿真步重新观测的方案，需在独立配置显式设 horizon 为 5、插值乘数为 1，核对每次实际发包行数、执行步数与回包时刻。
3. 真机侧先核实双臂参考姿态、工具偏移和夹爪开距对应关系，按任务分别报告。所有标定与参数选择限开发数据，保持盲测封存。
