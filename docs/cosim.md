# 逐子步双向力耦合

`sim_cosim` 是 Agent 图中的独立操作。它将一个软体离散为有质量的四面体体积和弹性粒子表层。模型只使用封存的初始场景和外部夹爪驱动。输出为表层积分得到的材质点轨迹，可直接送入 `sim_score`、`sim_compare` 和渲染器。

## 选择与边界

先运行 `sim_route`，传入 `needs=["driven_solid"]` 并省略设备过滤。查看 `driven_solid.couplings`。普通求解器列表沿用原契约。预检探测解释器，实际运行还会检查设备、路由封存、场景质量和步长。配对失败时停止，不隐式替换引擎。

| 输入 | 取值 |
| --- | --- |
| scene 和 route | QC 为 ok 的 solid 场景及上游 route/dest |
| core | sofa 的共旋四面体 FEM，或 mujoco 的原生三维 flex |
| skin | warp 的 CUDA 中心力弹簧与半隐式欧拉，或 newton 的 XPBD 粒子弹簧 |
| device | 字符串 2 或 3，体积求解使用 CPU，表层使用指定的物理 GPU |
| mode | 默认 two_way。one_way 只切断表层传回体积的力，用于对照 |

依赖环境见 [引擎指南](engines.md)。Linux 通过本地 socketpair 在独立解释器间通信。默认每帧 24 子步，30 Hz 输入对应 720 Hz 交换频率。默认总质量由体积和 230 kg/m³ 的假设密度估算，体积占 80%，表层占 20%。参数范围见工具卡。连接频率、阻尼、邻居数、材料和质量比例均需针对对象验证。

本操作描述同一软体的两个域，夹爪位姿和开度是外部给定的，夹爪自身不会因反力而移动。夹持和碰撞力加在体积节点，两个域各自承受重力和地面接触。没有通用刚体碰撞、绳索、自碰撞、流固耦合或任意引擎间自动互换。旧版 `sim_coupled` 的平板压垫任务和 `sim_blend` 的事后轨迹融合保留。

## 步进协议与验证

1. 每个端口以同一步号交付世界坐标系中的位置和速度。协调器在全部端口就绪后计算连接力。多条连接在同一状态上累加，禁止用先更新的一端驱动另一端。
2. 以局部加权仿射坐标生成常量矩阵 H。间隙和相对速度分别为 Hx−y、Hv−w。连接弹簧阻尼采用集总质量的后向欧拉近似。令 A = I/mₛ + HHᵀ/m꜀，b = c + hk，求解 (I + hbA)F = k(Hx−y) + b(Hv−w)。h 为步长，k 和 c 为弹簧与阻尼系数。mₛ 和 m꜀ 是两个域各自的单节点质量。
3. 表层接收 F，体积接收 −HᵀF。映射的行和为 1，保证界面合力抵消。该分区方法每个子步交换一次，不迭代求解完整系统的隐式平衡，也不保证角动量严格守恒。单向对照保持相同的连接计算，仅把体积回力置零。
4. 每个求解器将内部力、外载和界面载荷积分一步。协调器复核步号、有限值、速度和四面体体积比。进程退出后核验端口步数。输出含代码摘要、参数、GPU UUID 和引擎版本。
5. `interface.npz` 保存 H、dt、每帧体积节点、每步质心、界面合力、外部合力、实测动量增量、最大间隙和最小体积比。数组中的两端依次为体积和表层。合力抵消来自映射构造。还应独立检查实测动量增量与总冲量之差，并比较关闭反馈后两端的运动。小残差无法证明真实视频预测更准确。

扩展时在 `backends/cosim_port.py` 实现 state、step 和 close，注册受信任的端口并声明设备、路由和参数范围。通用 Coordinator 可组合多个命名端口和连接，连接实现 loads(a,b)，返回两端节点力和诊断量。新增场景需要明确状态映射、外力归属、质量和积分稳定条件。当前开放给 Agent 的场景为双域软体。

## 复现实验

在仓库根目录设置 PYTHONPATH 为当前目录。PRIOR 指向已有的 Deform360 封存交互数据目录。W 选择全新目录。

```bash
export PYTHONPATH="$PWD"
A=examples/agent
W=runs/step-example
python "$A/cases.py" "$PRIOR" "$W"
sed 's/"mode": "two_way"/"mode": "one_way"/' "$A/cosim.json" > "$W/control.json"
python -m openr2s lab trial "$W/control.json" "$W/dev.json" "$W/control" --plugins "$A/plugins.json"
python -m openr2s lab trial "$A/cosim.json" "$W/dev.json" "$W/feedback" --plugins "$A/plugins.json"
python "$A/feedback.py" "$W/control" "$W/feedback"
OPENR2S_COSIM_TESTS=1 python -m unittest -v tests.test_cosim
```

在验证阶段确定配置后，按 [Agent 实验指南](agent-experiments.md) 使用 lab freeze 和 lab test。测试集只做冻结配置的评估。示例 preview.py 支持 SOFA + Warp 双向计划和既有融合计划。
