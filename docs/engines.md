# 可选仿真引擎

通过 Agent 图或 lab 调用 [sim_cosim](cosim.md)，可在 SOFA 或 MuJoCo 体积与 Warp 或 Newton 表层之间逐子步交换力。

使用 GPU 2、3 比较自研方法、Newton、Warp、Taichi 及多引擎轨迹组合时，请按 [GPU 候选实验](gpu-study.md) 执行。下文保留已有 CPU 实验的入口和说明。

Deform360 单双夹爪轨迹、绳索与软体求解、验证选型及测试见[实测交互指南](interactions.md)。

新增 SOFA、SAPIEN、PyBullet、Pymunk、PyElastica、MuJoCo、跨引擎接触与观测评分见[场景指南](scenes.md)。

Agent 先运行 `python -m openr2s engines`，用返回的任务、设备和依赖信息选择操作。只提交当前实验要用的节点。完整的 [CPU 示例](../examples/engines.json) 用于验收所有可用路径。新增操作保留旧工具的行为和输出。

| 操作 | 任务 | 可用环境与边界 |
| --- | --- | --- |
| `sim_newton` | drop、slide、push | NVIDIA Newton XPBD，CPU 或 CUDA |
| `sim_warp` | drop、fit_gravity | Warp 自定义半隐式接触核，反向自动微分只对接触前的自由飞行损失求导 |
| `sim_taichi` | drop、mpm | CPU 或 CUDA。三维弹性 MLS-MPM，固定泊松比 0.25，48³ 网格 |
| `sim_physx` | drop、slide、push | SAPIEN 的 PhysX CPU 系统，无需加载渲染器 |
| `sim_usd` | drop、slide | 生成并重开检查 USD Physics 初始场景，含相机、材质、地面和刚体 |
| `sim_isaac` | drop、slide | 可选 Isaac Sim 5.x 无界面入口。需要已配置的独立运行时和兼容 GPU，物理世界使用 CPU，未验证完整运行 |
| `sim_compare` | 轨迹对照 | 检查 2 至 12 组封存的同条件刚体输出。以第一组为参照计算三维位置 RMSE |

## 配置与执行

在宿主环境安装 OpenR2S。各后端用独立子进程，解释器由宿主指定，图中不能传入命令或解释器路径。下表给出本次验证使用的版本，具体安装须匹配本机驱动与各发行包要求。每个解释器都要有 NumPy。

| 环境变量 | 验证配置 |
| --- | --- |
| `OPENR2S_NEWTON_PYTHON` 与 `OPENR2S_WARP_PYTHON` | 可共用安装了 `newton==1.7.0` 和 `warp-lang==1.18.0` 的 Python |
| `OPENR2S_TAICHI_PYTHON` | `taichi==1.7.4`，`numpy==1.26.4` |
| `OPENR2S_PHYSX_PYTHON` | `sapien==3.0.3`，`numpy==1.26.4` |
| `OPENR2S_USD_PYTHON` | `usd-core==26.11` |
| `OPENR2S_ISAAC_PYTHON` | 单独部署后显式指定支持 `isaacsim.SimulationApp` 的解释器，未提供时不启动 |

用绝对路径设置所需变量。除 Isaac Sim 外，未设置时使用宿主 Python。`detected` 表示解释器能定位模块，实际驱动、设备和求解结果仍须实跑验证。主机需为 Isaac Sim 单独限制可见的 Vulkan 设备，并确保所选设备与 CUDA 映射一致。

~~~bash
python -m openr2s engines
python -m openr2s catalog
python -m openr2s graph examples/engines.json --out runs/engine-demo
python -m openr2s verify runs/engine-demo
OPENR2S_ENGINE_TESTS=1 python -m unittest -v tests.test_engines
~~~

默认 `device` 为 `cpu`。Newton、Warp、Taichi 支持在节点中指定物理卡 `"2"` 或 `"3"`，以 UUID 隔离后用逻辑设备 0。配置了 `OPENR2S_V2` 时复用该环境的只读 GPU 锁。Isaac 节点须显式指定设备。缺少运行时、必要输入或注册资源会返回 `missing_inputs`，依赖节点进入 `blocked`。检查节点的 `status.json` 和 `worker.log` 后再决定补充资源、修改方案或重新执行。不会自动替换所选引擎。

## 实验输入与输出

坐标系 Z 向上，长度为米，时间为秒，密度为 kg/m³，杨氏模量为 Pa。重力加速度固定为 9.81 m/s²。刚体默认 240 Hz、240 步，示例中包含初始时刻的 241 帧。接受 `hz`、`steps`、`density` 等数值输入。频率取 30 至 2000 的整数，至多 3000 步且总时长不超过 10 秒。

- `drop` 为无摩擦落球。默认 `height=0.35` 指球心，`radius=0.05`，`vx=vz=0`。Warp、Taichi 在地面直接截断竖直运动。Newton 和 PhysX 使用各自的接触求解器。
- `slide` 为水平滑动立方体，`radius` 表示半边长，默认 `vx=1`、`friction=0.35`。输出理想库仑滑移距离和末位置误差。
- `push` 用运动学推头沿 X 推动静止立方体。`drive` 给出从零时刻开始的有序 `[时间, 推头中心 x]`，分段线性插值，最后一段后保持。推头半长 0.01 米，速度上限 2 m/s。这是末端接触基准，未覆盖机器人关节动力学。
- `fit_gravity` 读取 `source: {"$ref":"xpbd/dest"}`，校验上游结果，仅向子进程传递观测轨迹、帧率、步数、半径和来源校验值。需要至少 6 帧接触前数据。初值 5 m/s²，用 Warp Tape 求损失梯度，按离散自由飞行模型的解析曲率更新一次。该合成测试只检验跨工具辨识链路。
- `mpm` 默认 120 Hz、60 步，`height` 指物体最低点的初始离地高度。默认 512 粒子弹性块，也可接收 `shark_mesh` 的 `dest` 或注册网格。每个四面体的体积均分给四个节点，以保持总质量。网格沿用原姿态，水平居中。可覆盖 `density`、`friction`、`young_pa`。这项实验验证自由落体与网格接触，不能据此替代已标定的 Genesis FEM 支撑模型。

已有四面体网格时，在可信的资源表中注册含 `mesh.json` 和 `volume.npz` 的目录，以 `--assets assets.json` 传给 graph。资源名为 `shark` 时的示例计划如下。

~~~json
[
  {"id":"fall","op":"sim_taichi","inputs":{"task":"mpm","device":"3","mesh":{"$data":"shark"},"height":0.035,"young_pa":7500}}
]
~~~

每次使用新的输出目录。查看各节点下的 `output/metrics.json`、`request.json` 和 `manifest.json`。求解节点写入 `states.npy` 及带时间戳的 `trajectory.csv`，按 xyz、线速度 xyz 排列。MPM 轨迹记录质心，另存首、中、末三组粒子快照。USD 输出 `scene.usda`，相机位于 `/World/Camera`，未生成传感器帧。耗时包括进程启动和编译。结果文件校验通过只说明文件完整，跨求解器一致性和实拍拟合精度需分开评价。
