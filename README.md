![OpenR2S，机械臂与数字物体概念图](docs/images/openr2s.png)

**简体中文** · [English](README_EN.md)　｜　[快速开始](#快速开始) · [物体实验](#抽纸仿真中的重力对照) · [自己的数据](#使用自己的数据) · [使用 Agent](#使用-agent) · [仿真与渲染](#仿真与渲染) · [Apache-2.0](LICENSE)

# OpenR2S

**从真实交互视频构建可编辑的物理模型，在仿真中复现动作、设计新任务。**

[**Logos Robotics · 逻各斯智能**](https://github.com/Logos-Robotics)　·　让天下没有难做的具身应用

我们希望开发具身应用像搭积木一样简单。把物体模型、机器人动作和评测方法分开，开发者就能在同一个物体模型上尝试不同的抓点和轨迹，用相同的标准比较结果。

OpenR2S 是我们首批开源的 Real-to-Sim 工具包，面向机器人操作。你可以根据实拍视频和测量数据建立可编辑的物体模型，用一段录像估计物理参数，再用另一段独立录像检验模型对运动或形变的预测。你也可以从已有的物体模型、标定数据或机器人轨迹开始。

## 快速开始

在 Linux 上使用 Python 3.11 或更高版本。从仓库根目录运行以下命令。入门流程只需 CPU，无需相机、机器人或预训练权重。

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

python -m openr2s demo --out runs/demo
python -m openr2s verify runs/demo
~~~

`demo` 生成两段合成视频，用第一段估计运动参数，再用第二段检查预测。先打开 `runs/demo/track-2.csv`，逐帧对照观测轨迹、模型预测和匀速基线。

| 输出文件 | 用途 |
| --- | --- |
| `case.json` | 查看输入视频、尺度、初始条件与数据分组 |
| `parameters.json` | 读取拟合后固定的参数 |
| `track-*.csv`、`metrics.json` | 查看逐帧轨迹与各段视频的误差 |
| `manifest.json` | 供 `verify` 检查输出是否缺失或发生变化 |

每次运行请使用新的输出目录。`verify` 检查文件完整性，物理模型的适用性需要用独立观测判断。

## 抽纸仿真中的重力对照

**夹爪沿同一条轨迹抽纸，重力对纸巾形状有多大影响？** 在正常重力下，仿真末帧中纸巾两个上角相对夹持点的平均下垂量为 **24.63 mm**。关闭重力，保持其他条件不变，平均下垂量降到 **1.01 mm**。

[![OpenR2S 抽纸仿真。左侧是两组末帧网格，右侧是相同夹持轨迹下纸巾两个上角的平均下垂量随时间的变化。](docs/images/openr2s-tissue.png)](docs/reproduction.md#numerical-runs)

[复现抽纸实验](docs/reproduction.md#numerical-runs) · [查看四组物体实验](docs/reproduction.md#four-object-experiments) · [按场景选择工具](docs/scenes.md)

## 从观测到新动作

![从视频观测、资料检索和几何建模，到参数辨识与机器人仿真](docs/images/workflow-zh.svg)

- **构建物体**　结合关键帧、实测尺寸和公开资料确定部件关系。分别编辑可视网格、碰撞体和关节，让外观细节与接触计算各自可调。
- **辨识物性**　从位移、形变或液面变化中估计可观测的参数。保存驱动、参数和逐帧误差，方便回看模型从何时开始偏离实拍。
- **迁移到新动作**　固定物体参数后，改变抓点、运动轨迹或环境布局。可用单臂或双臂 PiPER 复现原操作，并检查新轨迹的关节限位、速度和末端位姿。

## 实验工具与引擎

[RSI 候选评审与回放](docs/review.md) 可跨求解器版本重算三维轨迹误差，检查单段退化、末帧偏差和穿地，并显式选择或回退版本。

[Agent 通用实验](docs/agent-experiments.md) 通过同一份工具目录调用算法、引擎和自定义扩展。可以提交新的任务图、比较多轮验证结果、冻结方案及回退，保留既有实验入口。

[按场景选择工具和引擎](docs/scenes.md) 支持关节操作、夹取、体积软体、刚柔接触、绳线、布料、颗粒和浅水实验。用 `python -m openr2s coverage` 查看候选与限制。

[多引擎适配与示例](docs/engines.md) 支持按需选择 Newton、Warp、Taichi 和 SAPIEN PhysX，也可导出 USD Physics 场景。Isaac Sim 运行入口仍待实机验证。

[V7 高保真流程与回退验证](docs/fidelity.md) 支持用同一组状态生成快速预览和 Cycles 成片。旧版成片脚本保持原有行为。

## 使用 Agent

在仓库根目录打开支持 Agent Skills 的客户端。在 Codex 中可以用 `$openr2s` 调用[项目 Skill](.agents/skills/openr2s/SKILL.md)。首次使用时，可以把下面这段话发给 Agent，将路径换成你的素材目录。

~~~text
$openr2s 请检查 data/captures/ 下的交互视频，按物体和完整动作分组。
先说明哪些量可以测量，哪些量需要假设，再选一个可验证的目标完成建模与参数辨识。
把模型、复现命令和验证记录保存到新的运行目录。模型验收后再规划新动作。
~~~

其他客户端可以直接读取 [AGENTS.md](AGENTS.md) 和 Skill，或复制[中文任务模板](openr2s/prompts/zh.md) · [English prompt](openr2s/prompts/en.md)。按需填写驱动、预测目标、新动作、联网权限和交付要求。

安装后也可以在终端打印模板。此命令只输出文本，不会启动 Agent、联网或读取你的素材。

~~~bash
python -m openr2s prompt --lang zh
~~~

## 使用自己的数据

### 1. 确定驱动和预测目标

先确定仿真开始时已知什么、操作过程中给定什么，以及希望预测什么。比如，给定容器的倾斜轨迹，可以预测液面变化。实拍中后续的液面高度只用于评分。

保留原始时间戳，记录尺度、坐标系和单位。同一次交互的不同机位、裁剪和转码版本应放在同一组。用独立的交互片段做留出验证。

### 2. 选择输入方式

| 已有数据 | 从哪里开始 |
| --- | --- |
| 原始视频和物体信息 | 参考[语义配置](examples/semantic.json)准备建模片段和本地视觉权重。分类结果需人工核对，公开资料检索默认关闭 |
| 标定后的侧视视频 | 使用[滚动轨迹模板](examples/rolling.json)填写视频路径、每米像素数和初速度，运行 `fit` |
| 已有几何、轨迹或测量数组 | 按[工具目录](toolbox/docs/toolbox_capabilities.json)选择操作，通过 JSON 任务图传递输入和中间结果 |

`fit` 当前支持固定相机下的平面滚动。准备两次独立释放的片段，物体向画面右侧运动，每帧可见一个绿色标记。把配置与视频放入 `data/`，按实测值修改模板后运行。

~~~bash
python -m openr2s fit data/rolling.json --out runs/rolling
python -m openr2s verify runs/rolling
~~~

### 3. 扩展到其他物体

遇到不同的机构或材料时，先选择能描述该运动的物理模型，再确定需要跟踪的量。`python -m openr2s catalog` 可列出可用操作。参考[任务图示例](examples/mass.json)组合计算步骤，或在[建模脚本](recipes/objects)中扩展几何、约束和驱动。将自定义任务图保存为 `data/plan.json` 后执行以下命令。

~~~bash
python -m openr2s graph data/plan.json --out runs/plan
~~~

[流程指南](docs/pipeline.md)介绍了视频分组、资料核对、参数搜索、对照实验和模型冻结。

## 仿真与渲染

按任务安装可选模块。例如，运行刚体仿真可执行 `python -m pip install -e '.[rigid]'`。建议为 Genesis 和 Blender 分别建立环境。

| 模块 | 用途 | 依赖或外部输入 |
| --- | --- | --- |
| `vision` | 本地物体分类与可选的公开资料检索 | 匹配的 ONNX 权重、分词器和预处理配置 |
| `rigid` | 刚体接触、关节和网格处理 | MuJoCo 4.2.0 |
| `fluid`、`surface` | 密封容器流体仿真与液面重建 | Genesis 1.6.0、兼容的 PyTorch，或已有粒子状态 |
| `render` | 场景搭建和影片渲染 | Blender 4.3、`rigid`、场景资产、机器人网格和字体 |

[PiPER 轨迹检查](docs/reproduction.md#piper-trajectories)需要兼容的 V100 URDF。轨迹用于数字仿真，实机部署前还需验证碰撞、扭矩和夹持稳定性。

展示视频按 **真实交互 → 仿真环境 → 机械臂同动作复现 → 机械臂全新动作** 排列。`assemble` 将准备好的四段视频合成带章节索引的影片。场景生成、外部资源和渲染命令见[仿真与渲染指南](docs/reproduction.md)。

## 参与开发

欢迎扩展观测方法、物体模型和求解器。提交前请阅读[贡献指南](CONTRIBUTING.md)，说明输入单位、适用条件和可复现的验证步骤。

## 许可证

OpenR2S 自有代码采用 [Apache License 2.0](LICENSE)。示例数据、图片、视频和模型资产的使用权需单独确认，详见[素材使用说明](ASSETS.md)。第三方依赖遵循各自的许可证。
