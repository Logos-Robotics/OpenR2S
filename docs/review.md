# 用同一套指标评审 RSI 候选

这个例子评估已对齐的三维材质点轨迹。Agent 可以修改算法、引擎、几何表示或参数。评审要求候选把输出映射回同一组点和帧。只有相机视频、没有对应点时，需要另行建立观测与评价方法。刚体姿态、液体和图像质量也需要专门指标。

## 复现一轮

先按[实测交互](interactions.md)准备校验过的处理数据，设置 DATA 指向数据目录。按[GPU 实验](gpu-study.md)配置 Warp，使用 Linux、可见的物理卡 2 或 3 和一个新输出目录。下面用章鱼演示，代码仓库不分发数据或模型权重。

```bash
A=examples/agent
W=runs/octopus-review
python "$A/review_cases.py" "$DATA" 096-octopus solid "$W"
python -m openr2s catalog --op sim_warp --probe
for v in fixed adaptive compact compliant
do
  python "$A/review.py" solid 2 "$v" > "$W/$v.json"
  python -m openr2s lab trial "$W/$v.json" "$W/dev.json" "$W/$v" --plugins "$A/plugins.json"
  if [ "$v" != fixed ]; then
    python -m openr2s lab judge "$W/fixed" "$W/$v" "$W/dev.json" > "$W/$v-decision.json"
  fi
done
```

第 0 段为 A，可用于拟合。本例记录 A 的诊断分数，固定对照使用 18 mm 接触半径，自适应方法按每段初态点间距计算半径，没有据此训练网络。第 5、6 段为 B1。第 7 至 9 段为 B2，冻结后再打开评分。每段预测都需要本段初始几何和实测夹爪控制，后续观测只进入评分。每个物体独立选型，绳索用 strand。已经反复观察过的 B2 只适合回归检查。

## 判断依据

`lab compare` 比较同一实现的汇总分数。`lab judge` 可跨实现，使用当前裁判从两份封存预测及对应观测重算 B1，记录裁判和两次实验的摘要。默认读取 predict 节点，可传 `--node`。检查分组、事件去重、文件摘要、点身份、帧序列和初始位置。摘要用于检出误改，不能替代可信的执行环境与代码审查。

- 去掉首帧后，对每个时间和点计算三维欧氏距离，取均值 EPE、95 分位和末帧均值。所有段等权。
- 同时报告质心误差、去质心误差、相邻位移误差和按采样率换算的速度误差。去质心后仍包含旋转。穿地指标取超出观测已有偏差的最大深度。
- 平均 EPE 至少改善 0.05 mm 且达到原值的 1%，并优于将初态保持不动的平均误差。
- 每段单独检查回退量。取绝对限值与原值乘相对限值中的较大者。EPE、质心、去质心、穿地使用 0.5 mm 和 10%，95 分位使用 1 mm 和 10%，末帧使用 1 mm 和 15%，相邻位移使用 0.15 mm 和 15%。这些是工程默认值，不代表统计显著性。新的数据协议应在看验证结果前确定阈值。

## 选择和回退

阅读 decision 文件中的 reasons 及逐段结果。只有通过检查的候选才进入本例的选择范围，多项通过时按 B1 平均 EPE 最小选择，无通过项则保留 fixed。以下命令示范 compliant 已获选的情形，选择始终为显式操作。若没有通过项，只冻结、选择和回放 fixed。

```bash
for v in fixed compliant
do
  python -m openr2s lab freeze "$W/$v" "$W/$v-lock"
  python -m openr2s lab select "$W/history" "$W/$v-lock"
done
python -m openr2s lab rollback "$W/history"
python -m openr2s lab select "$W/history" "$W/compliant-lock"
python -m openr2s lab replay "$W/history" "$W/test.json" "$W/eval"
python -m openr2s verify "$W/eval"
python -m openr2s lab test "$W/fixed-lock" "$W/test.json" "$W/control"
```

评审建议不会更改默认版本。跨代码版本重放需要恢复相应源码和依赖。冻结的对照与候选均可做回归检查。保留失败事件和全部 B2 结果，不能用 B2 重新选型。
