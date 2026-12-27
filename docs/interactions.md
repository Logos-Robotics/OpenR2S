# Deform360 实测夹爪驱动

使用 GPU 2、3 比较自研方法、Newton、Warp、Taichi 及多引擎轨迹组合时，请按 [GPU 候选实验](gpu-study.md) 执行。下文保留已有 CPU 实验的入口和说明。

使用 `python -m openr2s interactions` 从实测初态和动作启动专业引擎。先按任务和环境筛选，再在相同的动作和材质点上比较。旧的 RSI 01 结果可显式提供作对照。此入口不会自动调用历史求解脚本。

| 场景 | 工具图任务 | CPU 求解器 |
| --- | --- | --- |
| 单根绳索 | `driven_strand` | MuJoCo 球铰链、PyBullet 胶囊链 |
| 可离散成单一连通体的软体 | `driven_solid` | MuJoCo flex 四面体、SOFA 共旋四面体有限元 |

## 输入与环境

从仓库根目录执行，使用 Python 3.11 或更高版本及 `pip install -e '.[rigid]'`。额外引擎可以独立安装。将 `OPENR2S_MUJOCO_PYTHON`、`OPENR2S_PYBULLET_PYTHON`、`OPENR2S_SOFA_PYTHON` 分别指向可执行的解释器绝对路径，默认使用当前解释器。各环境需要 NumPy，SOFA 环境还需能导入 Sofa 和 SofaRuntime 并加载有限元插件。已测 MuJoCo 4.2.0、PyBullet 3.2.7 与 SOFA v26.06。先用 `python -m openr2s engines` 检查环境，实际可用性以节点执行记录为准。

每个物体需要 0 至 9 共十段匹配的 Deform360 处理结果。以下路径相对数据目录。请使用可信来源，原始机器人日志使用 NumPy 对象容器。

```text
meta/<object>.json
downloads/processed/<object>/episode_<n>/
    metadata.json
    robot/robot.npy
    start_obj_pcd.ply
    pcd_clean.tar
```

- 物体索引含 `sequences["<n>"]` 的 `bimanual` 和 `nonprehensile`，以 yes/no 标记。每段元数据给出 `start_frame`、`frame_num` 和 `fps`。日志需要逐帧的 `T_worlds` 与 `openings`。每段列出的四个文件均需同路径附加 `.ok` 的摘要文件，内容为可信 SHA-256 或 Git blob SHA-1。解码前检查摘要。
- 适配器按初态选取 192 个材质点，从 Y 向上转换为 Z 向上，长度用米。根据一到两组实测六自由度轨迹、开度和 UMI 夹具标定生成指垫运动。每段封存 `scene.json` 和 `initial.npz`。引擎子进程只接收初态与动作文件和数值请求。观测轨迹由评分端从 `pcd_clean.tar` 内的 `pcd_clean/000000.npz` 等按实际帧号读取 `pts`。
- 当前依赖处理后的点云及机器人日志。单靠视频无法直接驱动此入口。图像渲染还需要独立的显示网格、相机和外观资产。

## 执行与选择

```bash
python -m openr2s interactions "$DATA" \
  --objects 001-rope:strand 102-stress-ball:solid 096-octopus:solid \
  --profiles examples/driven_profiles.json --jobs 4 --out runs/driven
python -m openr2s verify runs/driven
```

每次使用新目录。可只给一个物体。Agent 可在 [配置](../examples/driven_profiles.json) 中按任务和引擎指定至多八组参数。未指定的可用引擎使用一组默认值，显式给出空数组可排除该引擎。密度单位为 kg/m³，杨氏模量为 Pa，夹持响应时间为秒。参数范围见 `physical_scene.perform`。

1. `sim_route` 返回候选、环境缺口和设备条件。仅对匹配任务、运行时可用且有候选配置的引擎调度。每个驱动节点都要求封存的场景与路由结果。缺参时检查 `status.json` 的 missing 和下游 blocked，运行错误检查 `worker.log`。缺少全部可用候选时停止。
2. A 组第 0 至 4 段为各引擎分别拟合参数。B1 第 5 至 6 段按段均三维材质点误差选择引擎。`static_drive` 与 `no_initial_patch` 表示动作几乎静止或无法在初态确定夹持区。A、B1 记录并排除无效段，要求每个入选配置覆盖全部有效段。B2 遇到无效输入即停止。
3. `study/frozen.json` 固定参数、引擎、路由及求解代码摘要。B2 第 7 至 9 段分别评估入选者和对照，禁止按测试分数重选。评分前检查帧号、点身份和初态一致性。EPE 为去除首帧后各点的三维欧氏距离均值，单位毫米。`sim_compare` 只衡量引擎间差异。`sim_score` 使用实测轨迹。
4. 查看 `study/report.json` 和各节点的 `request.json`、`engine.json`、`prediction.npz`。核实实际引擎、步数、配置和状态。入选引擎失败会报错。若另有同一物体和划分的 RSI 01 结果，可运行 `python -m openr2s.interaction_report runs/driven "$RSI01" runs/comparison`。它重算 B2 分数，在 `comparison.json` 中按 B1 决定是否建议替换。此报告不会修改旧配置。反复使用的测试数据仅用于回归。

## 独立工具图示例

下面从上次实验复用一段绳索初态和观测，使用默认参数做两套独立求解。相对路径以资产清单所在目录为准。正式研究以冻结配置为准。

```bash
echo '{"scene":"driven/inputs/001-rope/7","target":"driven/study/B2/001-rope/7/observations.npz"}' > runs/strand-assets.json
python -m openr2s graph examples/driven_strand.json --assets runs/strand-assets.json --out runs/strand-graph
python -m openr2s verify runs/strand-graph
```

[示例图](../examples/driven_strand.json) 通过引用传递路由、预测及评分所需的资产。若只需预测，移除评分节点及 target。只有一个可用引擎时，移除另一个引擎、对应评分和双引擎比较节点。

## 适用范围

夹爪为运动学驱动，支撑面默认取初始高度低分位。绳索模型无自碰撞。软体使用粗体积网格与近似的局部夹持，SOFA 的夹持和接触由适配器计算外力。没有力传感闭环、完整接触重建或任意拓扑支持。点误差不衡量纹理、相机或光照质量。
