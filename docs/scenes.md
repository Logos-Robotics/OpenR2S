# 场景、需求与引擎选择

先明确要预测的物理量、尺度、视角、交互方式、驱动、材料、接触边界和评估数据。下列清单按任务区分真实观测、几何建模、物理预测、传感器输出和评分。一个求解器能完成某个基准，并不说明它覆盖同类场景的全部需求。

~~~bash
python -m openr2s coverage
python -m openr2s coverage joints grasp sensing --device cpu
python -m openr2s engines
python -m openr2s graph examples/scenes.json --out runs/scene-check
python -m openr2s verify runs/scene-check
python -m openr2s graph examples/score.json --assets examples/score-assets.json --out runs/score
~~~

[场景示例](../examples/scenes.json) 是一组独立的验收实验。日常规划只选择目标相关的节点。图中可先调用 `sim_route`，输入 `{"needs":["grasp","coupling","tactile"],"device":"cpu"}`。读取返回的候选与限制后，由 Agent 编写下一张任务图。`candidate` 表示探测到模块及所选设备类型的接口，运行时仍会检查驱动与数值结果。`tools` 和 `recipe` 分别指专用操作和命令行流程。遇到 `missing_runtime` 或 `gap`，先核实缺少的环境或物理模型。查询没有启动求解器，也不会自行选择备用引擎。

## 需求与尚未覆盖的条件

见 [机器可读的场景定义](../openr2s/coverage.py)。表中所有工具均按当前实现范围描述。

| 场景 | 可复用的能力 | 当前边界或下一步 |
| --- | --- | --- |
| 语义、材料类别 | 语义准备、材料先验 | 本地权重与类别复核 |
| 标定、多视角几何 | 标记位姿、三角化、配准 | 需要尺度、匹配和标定 |
| 运动、形变、接触 | 点跟踪、DIC、时间同步 | 遮挡下的驱动力有歧义 |
| 网格、质量 | 鲨鱼体网格、质量积分 | 其他物体需已验证离散化 |
| 刚体、推物 | Newton、PhysX、PyBullet 等 | 标准几何，水平面和单轴推头 |
| 平面碰撞 | Pymunk | 双圆盘，无桌面摩擦 |
| 门铰链、抽屉 | SAPIEN、PyBullet | 单关节，无锁扣及闭环机构 |
| 夹取和打滑 | SAPIEN 双指夹取 | 规定运动的指尖，非全臂控制 |
| 机械臂运动学 | PiPER 专用流程 | 需独立描述和资产 |
| 体积软体、支撑 | SOFA FEM、Genesis 专用流程 | 各自的载荷和支撑条件不同 |
| 大形变弹性体 | Taichi MLS-MPM | 无塑性断裂 |
| 跨引擎刚柔接触 | PyBullet 与 SOFA | 竖直压板，固定底座，法向接触 |
| 薄片、布料 | MuJoCo flex、原纸张流程 | 无多层自碰撞、撕裂 |
| 绳线和杆 | PyElastica | 单端固定，无绳结 |
| 颗粒 | PyBullet 球群 | 无多粒径、黏聚标定 |
| 浅水和容器液体 | 一维浅水、已有 Genesis 密闭容器流程 | 不适用于出流飞溅 |
| 可微反演 | Warp 自由飞行损失 | 不对全部接触过程求导 |
| 传感器 | PyBullet CPU RGB-D 和目标掩码 | 末帧虚拟相机，无真实噪声和 RTX |
| 场景交换与成片 | USD、Blender 专用流程 | 完整 Isaac Sim 仍待验证 |
| 评估 | 条件对照、观测轨迹评分 | 不同坐标系和不同观测点不能直接混比 |
| 人手联合重建、触觉 | 仅能复用已有跟踪与标定工具 | 缺手部模型、遮挡约束、指尖力标定 |
| 三维倒液、混合 | 仍有缺口 | 评估 SPlisHSPlasH，先测自由表面与出入流守恒 |
| 塑性、切割和断裂 | 仍有缺口 | 需要破坏试验与失效本构 |
| 轮地、移动机器人 | 仍有缺口 | 遇到地形数据时评估 Project Chrono |
| 六自由度多臂刚柔控制 | 仍有缺口 | 可评估 Drake 的控制与分析接口，仍需接触映射和稳定性测试 |
| 热、气动、电磁等 | 仍有缺口 | 等有边界条件、可观测量和独立验证数据再选型 |

## 可复现环境

使用 [引擎指南](engines.md) 的独立解释器约定。主程序 Python 3.11 或更高，外部子进程可使用单独的 Python 3.10。保持不同解释器的 NumPy 和二进制依赖隔离，所有新任务运行于 CPU。未提供依赖时相关图节点报告 `missing_inputs`。供应商包与受限资产不随代码分发。

| 操作 | 宿主变量 | 本轮验证 |
| --- | --- | --- |
| sim_sofa | OPENR2S_SOFA_PYTHON | [SOFA v26.06.00](https://github.com/sofa-framework/sofa/releases/tag/v26.06.00) 官方 Linux Python 3.10 压缩包，SofaPython3、NumPy 1.26.4 |
| sim_sapien | OPENR2S_SAPIEN_PYTHON | SAPIEN 3.0.3，未指定时复用 OPENR2S_PHYSX_PYTHON，底层同为 PhysX |
| sim_pybullet | OPENR2S_PYBULLET_PYTHON | pybullet 3.2.7 DIRECT，CPU TinyRenderer |
| sim_coupled | OPENR2S_COUPLED_PYTHON | 同一进程需同时导入 SOFA、PyBullet，默认复用 SOFA 解释器 |
| sim_pymunk | OPENR2S_PYMUNK_PYTHON | pymunk 7.4.0 |
| sim_elastica | OPENR2S_ELASTICA_PYTHON | pyelastica 0.3.3.post2，首次运行需要编译缓存 |
| sim_mujoco | OPENR2S_MUJOCO_PYTHON | mujoco 4.2.0，复用原 rigid 环境 |
| sim_channel | OPENR2S_CHANNEL_PYTHON | NumPy 有限体积法，默认主程序解释器 |

SOFA 解压须保留符号链接。令 SOFA_ROOT 指向包含 lib 和 plugins 的安装目录，SOFA_PYTHON_BIN 指向对应 Python 的绝对路径。可把以下内容存为可执行脚本，让 OPENR2S_SOFA_PYTHON 指向它。

~~~bash
#!/bin/bash
set -eu
export SOFAPYTHON3_ROOT="$SOFA_ROOT/plugins/SofaPython3"
export LD_LIBRARY_PATH="$SOFA_ROOT/lib:$SOFAPYTHON3_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$SOFAPYTHON3_ROOT/lib/python3/site-packages"
exec "$SOFA_PYTHON_BIN" "$@"
~~~

## 数据合同与控制实验

- 统一使用 SI 单位和 Z 向上，输入 `hz`、`steps`，步数不含初始帧。查看 `openr2s engines` 的 defaults。特殊任务接受 60–2000 Hz、2–1200 步、最长 5 秒，另有稳定性约束。每次用新目录，消费上游结果前先查状态。各节点通过 dest、metrics、trajectory 和专用产物传递信息。
- hinge 与 drawer 的 drive 是从零时刻开始的有序时间和目标位置对，单位分别是 rad、m。两引擎统一质量、惯性、目标及 PD 力律，显式关闭 PhysX 默认关节摩擦。resistance 为额外黏性阻力。joint.csv 保存时间、位置、速度、目标、控制力矩或力。根据求解后的关节状态和已知机构参数生成 world_from_body，可直接连接 hinge_axis_fit 与 prismatic_axis_fit。该回收测试使用已知结构。
- pinch 以规定夹爪位置夹取边长 50 mm 立方体。默认开度 49.9 mm，使用微量接触重叠。held 根据末帧高度和速度判定。零摩擦和开度 60 mm 是失败对照。未标定实际夹紧力。
- drop、slide、push 可在 sim_pybullet 中启用 capture，输出末帧 rgb.npy、depth.npy 和 mask.npy。内参和 world_from_camera 位于 metrics.camera。深度沿光轴，以米计。示例将其送入 backproject_depth，只有目标掩码内的点参与。
- fem 默认固定梁的一端，可接收带校验的 mesh 目录或 shark_mesh/dest，读取四面体拓扑，固定 X 最小端中 clamp_fraction 的区域，使用共旋转四面体 FEM，输出自由端质心、快照和最小体积比。示例外的鲨鱼试验使用原姿态，固定前 15% 的 X 范围，45 kPa、240 Hz、24 步。参数是实验假设。
- impact 同步推进自由落下的水平压板和底部固支软垫。各步根据顶面节点穿入量和相对法向速度计算单向罚力，加权节点载荷作用于 SOFA，同时将反力作用于 PyBullet 的压板中心。contact.csv 记录法向力、最大重叠与顶面平均压缩。仅交换法向力，未传递扭矩。压板冲量残差不代表整个耦合系统能量守恒。过度穿入或单元翻转将中断。
- rod 用 Cosserat 杆重力弯曲模型，cloth 使用双角固定柔性网格，grains 使用 80 个球，disks 使用两个等质量圆盘。分别检查弧长、悬垂、颗粒高度和动量误差。channel 采用一维 Saint-Venant 方程、Rusanov 通量和反射端点，保存逐帧水深及单位宽流量，检查体积漂移和静水平衡。
- sim_score 读取宿主注册的 [观测文件](../examples/analytic-drop.json)，字段为 event、split、task、tracked、time_s、xyz_m。只在观测时刻插值，不外推。须由实验负责人确保同一时间原点、单位、坐标系和驱动，且不同分组不共享同一交互。validation 可比较同一条件的多个求解器，test 只接收一个已冻结的候选，返回误差而不排序。示例使用解析合成轨迹，没有以真实视频验证泛化。
- 运行 `OPENR2S_SCENE_TESTS=1 python -m unittest -v tests.test_scenes` 会启动可选后端。常规 CI 只运行无需额外解释器的合同与数值测试。
