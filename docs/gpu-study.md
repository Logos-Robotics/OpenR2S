# Deform360 GPU 候选实验

本版本只执行一次明确提交的研究方案。Agent 可以修改配置或在新分支实现新模型。执行程序负责校验、求解、对照和生成建议，不启动常驻模型，不自动修改源代码或替换基线。

## 从工具图到对照

先按[实测交互指南](interactions.md)生成封存的 CPU 实验。它提供相同初值和驱动、独立评分数据及在 A 上筛选的对照。再次使用已有实验时保留原目录。研究入口接受原始的十段划分，示例中 001-rope、096-octopus 和 102-stress-ball 的 RSI 01 参数只用于这些物体。

```bash
python -m openr2s coverage driven_solid driven_strand
python -m openr2s engine-audit --scene "$PRIOR/inputs/102-stress-ball/5" --out runs/installed
python -m openr2s gpu-study "$PRIOR" --proposal examples/gpu_proposal.json --out runs/cuda
python -m openr2s verify runs/cuda
python -m openr2s.gpu_evidence "$PRIOR" runs/cuda > runs/cuda-evidence.json
```

只需要一项工具时可用图计划。例见 [CUDA 工具图](../examples/cuda_driven.json)，资产清单键为 scene 和 target，分别指向输入场景目录和同段 observations.npz。比较与融合都要求初态、帧号、点索引和场景摘要匹配。

```bash
python -m openr2s graph examples/cuda_driven.json --assets runs/assets.json --out runs/one
python -m openr2s graph examples/gpu_ablation.json --assets runs/assets.json --out runs/ablation
```

[单变量实验](../examples/gpu_ablation.json) 需要 B1 实心软体场景。它在相同的 Warp 求解器和实测动作上分别修改节点数、应变响应和接触核。查看 delta 输出的轨迹变化和 score 输出的实测误差。单个动作上的差异不能证明泛化。

各引擎的 Python 环境独立配置。使用 `OPENR2S_NEWTON_PYTHON`、`OPENR2S_WARP_PYTHON`、`OPENR2S_TAICHI_PYTHON`、`OPENR2S_RSI_PYTHON` 指定绝对路径。RSI 可通过 `pip install -e '.[rsi]'` 补齐依赖，需使用带 CUDA 的 PyTorch，另需 SciPy 和 NumPy。保留原绳索推压路径时还需要 Numba。GPU 按 nvidia-smi 物理编号 2、3 查询 UUID，分别传入只看到一张卡的子进程。日志的 cuda:0 是进程内编号。运行时模块检测和 GPU 执行验收是两道检查，无法启动时检查节点的 status.json 和 worker.log。

## 可以修改的模型

| 入口 | 可调整的内容 | 适用范围 |
| --- | --- | --- |
| sim_rsi | 邻接数、距离约束、局部弹性位移场混合、夹持释放 | 从初态重新运行原自研算法。显式指定 push 为 rod 时，桌面绳索推压使用原 CPU 杆模型并记录真实设备。其余走 CUDA |
| sim_newton | 节点数、近邻弹簧网络、约束强度、接触核 | Newton XPBD 弹簧积分，Warp 对夹爪与支撑面作投影 |
| sim_warp、sim_taichi | 离散密度、距离约束本构、触点衰减与摩擦 | 两个 CUDA 实现共享同一类物理假设。它们属于自定义约束求解，并未使用第三方完整软体模型 |
| sim_mujoco、sim_sofa、sim_pybullet | 见原始 CPU 实验各自的 profile | 按物体选择两套已封存控制组，显式复用预测并重新评分 |
| sim_blend | 两至十二个同场景结果及和为 1 的正权重 | 在材质点轨迹上做加权融合。不能据此推断守恒、接触力或双向求解器耦合 |

通过 Agent 图或 lab 调用 [sim_cosim](cosim.md)，可在 SOFA 或 MuJoCo 体积与 Warp 或 Newton 表层之间逐子步交换力。

其他专用引擎按任务路由。全量审计使用每个注册入口的一个原生任务，matrix.json 记录真实状态和缺失项。USD 只验收场景导出。Isaac Sim 需要额外的兼容环境。Genesis 的鲨鱼有限元属于独立配方。二维圆盘、液面、铰链等任务不会直接代替 Deform360 柔性体。

[配置](../examples/gpu_proposal.json) 的 candidates 每项指定 engine、device、params 和可选的 per_object。parent 是显式自研对照。可调整的主要量如下。

- samples 为求解节点数上限，k 为每节点的邻点数。GPU 新后端从初始点按最远点采样，位移插值回原始材质点。sim_rsi 直接使用所有初始点，仅改变邻接。
- material 可取 linear 或 hardening。后者在应变增大时用有界双曲正切项加强约束。Newton 当前只支持线性弹簧。stiffness 为算法系数，不能直接当作帕斯卡单位的杨氏模量。
- contact 可选 gaussian 或 compact，后者为有限支撑 Wendland 核。radius 以米计。新 CUDA 后端还可调 grip、friction 和 retention。推压以运动指垫的单向法向位移投影近似，抓取以初始指垫距离和开度控制。没有触觉反馈或完整自碰撞。
- weights 列出另一条候选轨迹相对 parent 的权重。例中 mix0xwarp 表示第一个权重给 Warp，其余给 parent。cpu0 和 cpu1 依照 frozen.json 的 cpu 表按物体解析。

## 实验记录和视频

输入通过校验的 A 组和 B1 组逐段执行候选。示例保留条件为 A 均值不变差、B1 平均三维点误差改善超过 1%、B1 任一段变差不超过 10%。这些是本轮实验选择的条件，可在下一次实验前修改。没有符合条件的改进时保留 parent。进入 B2 前保存 frozen.json，固定候选、分数、引擎代码及路由摘要。B2 第 7 至第 9 段按已冻结的规则单独评分，不反选。test.json 显示所有分段分数，report.json 汇总各物体和宏平均。重复使用已看过的 B2 只能作为回归检查。

配套的第 7 段显示资产需包含已标定的 poses、gap、cam、K、box、frames、hz、材质、颜色、面、首帧显示网格和支撑面。不从后续真实画面估计仿真运动。

```bash
python -m openr2s.gpu_film "$PRIOR" runs/cuda "$RSI01" runs/visual
python -m openr2s verify runs/visual
```

默认显示 B1 中最好的独立 CUDA 对照，范围为 Newton、Warp、Taichi。要展示按上述门槛保留的结果，请追加 `--show-selected` 并更换输出目录。两张卡分担每个片段的前后半段。使用 Blender Cycles CUDA，缺少设备会报错。clips.json 记录显示的引擎、参数、实际预测摘要和该段误差。
