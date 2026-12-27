# Agent 实验接口

由当前会话的 Agent 选择方法、编写工具、分析结果。每次调用只执行明确提交的计划。没有后台决策服务，实验结束不会自动替换模型。已有 interactions 和 gpu-study 可继续复现历史实验。

## 发现与执行

从项目根目录运行。先无数据验证一条跨工具链，示例使用合成的自由滑动片段辨识摩擦系数，再把同一数值交给 PhysX 和 Newton，比较两者在新初速度下的预测。需要按[引擎指南](engines.md)配置解释器及物理 GPU 2。

```bash
A=examples/agent
python -m openr2s catalog --json --plugins "$A/extensions.json"
python -m openr2s catalog --op sim_newton --probe
python -m openr2s lab trial "$A/slide.json" "$A/slide-cases.json" runs/slide
python -m openr2s verify runs/slide
```

统一目录中有算法、引擎、建模渲染、评分与扩展工具。使用同样的 id、op、inputs 节点和 `$data`、`$ref` 引用。目录中的设备表示适配器支持的范围，probe 检查运行时包。真实运行还会检查驱动、形状、单位、数值稳定性等。用 `graph PLAN --assets ASSETS --check --out NEW_DIR` 对原始节点列表做静态预检，使用扩展时另传 `--plugins`。检查 preflight.json、节点 status.json 与 worker.log。缺项由 Agent 补齐后提交新计划。普通 graph 只执行工具，不提供 lab 的评分目标隔离。

## 组织一轮实验

- 方案 JSON 包含 hypothesis、steps 和 metrics。每个指标提供 ref、unit、direction。ref 形如 `tracks/metrics/scores/0/epe_mm`，必须引用评分节点的有限标量。direction 取 min 或 max。自行选择指标和对照，不要求固定引擎、候选数量或指定数据集。
- 案例清单是数组。每项包含独立交互的 id、split、assets 和 targets。路径相对清单文件解析。使用 fit 和 validation 开发，test 只接受冻结版本。交互场景自带的 A、B1、B2 标记也会核对。不同相机视角须先按事件归组。
- 标为 `"stage":"score"` 的节点才可以引用 targets。先完成所有建模步骤，再提供目标文件句柄。评分结果不能传回同一轮的建模步骤。程序检查文件摘要复用、路径重叠及场景划分。标注错误、同事件的不同编码或显式写入算法的答案仍需作者审查。
- 所有案例预检通过才开始计算。各案例独立运行同一张图。若要跨案例拟合，先在 fit 案例的产物上运行训练图，随后把权重和来源固定在新方案里。lab 自身不会搜索参数或自动训练。发生错误时，检查未封存目录里的 preflight.json 或 cases 下的 results.json。不要把失败的目录当作版本。

### Deform360 示例

需要逐步交换作用力与反作用力时，使用 [双向耦合工具 sim_cosim](cosim.md) 和 `examples/agent/cosim.json`。

以下示例需已封存的[交互实验](interactions.md)目录 PRIOR，包含章鱼和减压球。用独立新目录保存所有结果。GPU 与 SOFA 环境见 [GPU 实验](gpu-study.md)。

```bash
A=examples/agent
W=runs/demo-lab
python "$A/cases.py" "$PRIOR" "$W"
for v in fixed adaptive sofa mixed
do
  python -m openr2s lab trial "$A/$v.json" "$W/dev.json" "$W/$v" --plugins "$A/extensions.json"
done
python -m openr2s lab compare "$W/fixed" "$W/mixed"
```

fixed 使用固定半径，adaptive 使用初始采样间距，sofa 使用四面体有限元。mixed 使用两组已拟合的示例权重。融合是材质点轨迹的加权组合，不保证物理耦合。两个评分工具分别衡量全时域三维点误差和末帧双向点云距离。

若需重新拟合，先跑 adaptive 和 sofa。再执行以下命令，仅用两段 fit 的预测和观测拟合凸组合系数，输出另一个可检查的计划。它以两种初始采样间距为插值端点。换物体、分辨率和采样方法后重新验证，不能把采样间距解释为材料属性。

```bash
python -m openr2s graph "$A/train-blend.json" --assets "$W/train-assets.json" --plugins "$A/extensions.json" --out "$W/trained"
python "$A/cases.py" "$PRIOR" "$W" --apply
python -m openr2s lab trial "$W/fitted.json" "$W/dev.json" "$W/fitted" --plugins "$A/extensions.json"
```

compare 只接受相同案例、输入摘要、评分子图、指标和核心代码的开发实验。improvement 为正代表沿目标方向改善。检查每个案例及建模输出后，由 Agent 明确决定下一轮修改。测试集没有自动排名。

## 冻结与回退

```bash
python -m openr2s lab freeze "$W/fixed" "$W/v1"
python -m openr2s lab freeze "$W/mixed" "$W/v2"
python -m openr2s lab select "$W/history" "$W/v1"
python -m openr2s lab select "$W/history" "$W/v2"
python -m openr2s lab current "$W/history"
python -m openr2s lab replay "$W/history" "$W/test.json" "$W/eval"
python -m openr2s lab rollback "$W/history"
python -m openr2s lab test "$W/v1" "$W/test.json" "$W/control"
```

冻结版本保存方案、扩展源码和接口、核心实现摘要、开发案例摘要。回退会向选择历史追加记录，不修改已有产物或源代码。使用独立的 history 目录。核心实现变化时请切回对应的项目版本后重放。第三方依赖、设备与资产仍需单独保存。环境变化可能导致数值差异。已查看过的测试动作只能用于回归。

## 增加新工具

参照 [接口清单](../examples/agent/extensions.json) 和 [接触尺度工具](../examples/agent/contact_scale.py)。将独立的 Python 源文件放在清单目录内，通过主机参数 `--plugins` 注册。工具名不能覆盖已有名字。支持 artifact、number、integer、boolean、string、object、array、json 字段。可设置 timeout_s、devices 和 sha256。设备字段由执行器管理。使用当前 Python 的独立子进程，按需提前安装依赖。

脚本从工作目录读取 input.json，将产物放在 output 下，在 result.json 返回声明的字段。artifact 输出使用相对 output 的路径，下游使用 `$ref` 获取。执行器检查类型和路径，自动保存运行日志、摘要及回执。新算法、训练、资产转换或新求解器均可走此接口。与内置评分工具组合时还要满足对应的文件及物理语义契约。

只加载经过审核的可信代码。扩展以当前系统用户身份执行，Python 隔离模式和文件句柄检查不构成系统沙箱。不可把未经审核的下载文件或任意命令作为工具运行。

## 对照渲染

提供已标定的 Deform360 第 7 段显示资产后，从源码根目录执行下列命令。此示例要求按上文将 mixed 冻结为 v2，使用包含两件物体的测试输出。复用首帧显示网格、相机、夹爪和光照，将仿真预测绑定到网格。使用 Blender Cycles 和 GPU 2、3。

```bash
PYTHONPATH="$PWD" python examples/agent/preview.py "$PRIOR" "$W/eval" "$RSI01" "$W/render"
python -m openr2s verify "$W/render"
```

首帧后的真实目标点只参与评估。视频为两个求解器的预测混合，无法据此验证接触力或能量守恒。示例权重只用两个物体各一段动作标定，历史测试集已被多次查看。
