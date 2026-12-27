"""Scope, prerequisites and boundaries of the supported experiments."""

import numpy as np

from .io import read, sha256_file

# Finite experiments, not general claims about a package's capabilities.
# key: description, engine tasks, existing operations, external recipe, remaining gap
NEEDS = {
    "driven_strand": ("实测夹爪驱动绳索","driven_strand","","","分段球铰链，初始抓取近似，无自碰撞"),
    "driven_solid": ("实测夹爪驱动软体","driven_solid","sim_cosim","","粗四面体，初始夹持区域近似，无触觉反馈"),
    "semantic": (
        "物体语义与材料先验",
        "",
        "semantic_prepare semantic_build material_prior",
        "",
        "离线权重、候选类别与人工复核",
    ),
    "camera": (
        "多视角标定与坐标配准",
        "",
        "pose_from_markers triangulate_points register_points fit_support_plane",
        "",
        "需标定、尺度与匹配点，未做任意视频自标定",
    ),
    "tracking": (
        "运动、形变与接触观测",
        "",
        "track_video_points dic_patch_track deformation_edges contact_intervals align_times",
        "",
        "遮挡、手部跟踪与真实接触力缺少通用解",
    ),
    "volume": (
        "几何与体积离散",
        "",
        "shark_mesh mass_integrate gaussian_mass_integral",
        "",
        "现有四面体建模依赖特定几何，任意物体需独立网格",
    ),
    "rigid": (
        "落球与滑动",
        "drop slide",
        "fit_ballistic_track free_slide_friction collision_diagnostic",
        "",
        "理想球、立方体与平面，不含任意形状",
    ),
    "push": (
        "末端推块",
        "push",
        "fit_planar_push friction_cone",
        "",
        "单轴运动学推头，无完整机械臂",
    ),
    "planar": (
        "桌面碰撞与动量传递",
        "disks",
        "planar_wrench momentum_to_twist",
        "",
        "二维双圆盘，无桌面阻力",
    ),
    "joints": (
        "门、抽屉及关节辨识",
        "hinge drawer",
        "hinge_axis_fit prismatic_axis_fit joint_resistance joint_dynamics_fit",
        "",
        "单自由度受控关节，未含门锁及多体闭环",
    ),
    "grasp": (
        "对夹抓取与打滑",
        "pinch",
        "grasp_transfer_score",
        "",
        "规定夹爪位姿，未建电机、触觉及多指手",
    ),
    "robot": (
        "双臂运动学与物体操作",
        "",
        "",
        "openr2s piper",
        "需独立 PiPER 资产，限既有回放，未闭环验证控制",
    ),
    "fem": (
        "软体有限元与材料辨识",
        "fem",
        "plush_fem shark_support indentation_fit cantilever_bending_fit",
        "",
        "SOFA 仅固定端重力载荷，Genesis 的形体与支撑另有约束",
    ),
    "mpm": (
        "大变形弹性体",
        "mpm",
        "mpm_step constitutive_work_fit",
        "",
        "弹性本构，未覆盖塑性、断裂与切割",
    ),
    "coupling": (
        "刚体与软体双向交换",
        "impact",
        "",
        "",
        "限竖直压板和固定底座，法向罚接触，未覆盖夹爪切向摩擦",
    ),
    "fabric": (
        "纸张、布料与薄片",
        "cloth",
        "planar_surface_strain drape_silhouette",
        "openr2s tissue",
        "固定两角，无自碰撞、撕裂与多层折叠",
    ),
    "cable": (
        "绳索、线缆与弹性杆",
        "rod",
        "beam_modulus",
        "",
        "单根固定端 Cosserat 杆，无打结和自接触",
    ),
    "granular": (
        "颗粒堆积与散落",
        "grains",
        "repose_profile",
        "",
        "80 个等径球，未标定多粒径或黏聚材料",
    ),
    "water": (
        "开口浅水波",
        "channel",
        "fluid_viscosity_fit",
        "",
        "一维平底湿床，反射边界，不含出流、飞溅或破波",
    ),
    "vessel": ("容器晃动", "", "", "rsi_fluid plan", "密闭容器专用，需要几何和运动记录"),
    "inverse": (
        "可微分物理与反演",
        "fit_gravity",
        "local_identifiability",
        "",
        "Warp 仅接触前的重力损失，未对全流程求导",
    ),
    "sensing": (
        "合成 RGB、深度、实例掩码",
        "capture",
        "backproject_depth cloud_distance",
        "",
        "仅 PyBullet 刚体末帧，未验证真实噪声、触觉或 RTX",
    ),
    "render": (
        "场景交换与高保真渲染",
        "usd",
        "fidelity_render fidelity_compare fidelity_trial",
        "",
        "USD 是初始场景，成片需独立资产和渲染环境",
    ),
    "evaluation": (
        "匹配条件对照与观测评分",
        "",
        "sim_compare sim_score score_curve rank_simulation_candidates",
        "",
        "验证集可排序，独立测试集只允许评分冻结候选",
    ),
    "hand": ("人手与物体联合重建", "", "", "", "缺手部网格、关节驱动及遮挡下的手物接触约束"),
    "pour": ("三维倒液、混合与飞溅", "", "", "", "需自由表面求解、出入流质量守恒和多视角真值"),
    "fracture": ("塑性、断裂、切割与拓扑变化", "", "", "", "需材料试验、失效准则和拓扑更新"),
    "tactile": ("触觉与力反馈", "", "", "", "缺指尖传感器模型及力标定"),
    "mobile": ("移动机器人、轮地与复杂地形", "", "", "", "缺轮地模型、地形和闭环控制试验"),
    "closed_loop": ("多臂六自由度刚柔闭环", "", "", "", "缺任意网格接触映射、稳定耦合与反馈控制"),
    "multiphysics": ("热、电磁、气动和多相耦合", "", "", "", "超出现有机械交互实验范围"),
}


def route(needs=None, device=None):
    from .engines import TASKS, runtime, GPU_DRIVES

    if needs is None:
        needs = list(NEEDS)
    if (
        not isinstance(needs, list)
        or not needs
        or any(not isinstance(k, str) or k not in NEEDS for k in needs)
    ):
        raise ValueError("Unknown or empty need. See openr2s coverage")
    if device not in (None, "cpu", "2", "3"):
        raise ValueError("Expected cpu, 2 or 3")
    cache = {}
    output = {}
    for k in needs:
        label, tasks, ops, cli, limit = NEEDS[k]
        candidates = []
        for engine, supported in TASKS.items():
            actual = sorted(set(tasks.split()) & set(supported)) if engine != "usd" else []
            extra = {}
            if k in ("driven_solid", "driven_strand"):
                extra = {"task": k, "device": (device if device in ("2","3") else "2") if engine in GPU_DRIVES else "cpu"}
            if "capture" in tasks.split() and engine == "pybullet":
                actual = ["drop", "slide", "push"]
                extra = {"capture": True}
            if "usd" in tasks.split() and engine == "usd":
                actual = list(supported)
            if not actual:
                continue
            if engine not in cache:
                cache[engine] = runtime(engine)[1]
            spec = cache[engine]
            missing = list(spec["missing"])
            devices=(["2","3"] if engine in GPU_DRIVES else ["cpu"]) if k.startswith("driven_") else spec["devices"]
            if device and device not in devices:
                missing.append("Unsupported device " + device)
            candidates.append(
                {
                    "op": spec["op"],
                    "tasks": actual,
                    "inputs": extra,
                    **({"required_artifacts": ["scene", "route"]} if k.startswith("driven_") else {}),
                    "devices": devices,
                    "missing": missing,
                    "detected": spec["detected"],
                }
            )
        status = (
            "candidate"
            if any(not a["missing"] for a in candidates)
            else "missing_runtime"
            if candidates
            else "recipe"
            if cli
            else "tools"
            if ops
            else "gap"
        )
        output[k] = {
            "label": label,
            "status": status,
            "solvers": candidates,
            "tools": ops.split(),
            "recipe": cli,
            "limit": limit,
        }
        if k == "driven_solid":
            from .cosim import CHOICES
            eligible = {z["op"] for z in candidates if z["detected"] and not z["missing"]}
            output[k]["couplings"] = [
                dict(op="sim_cosim", core=a, skin=b, devices=CHOICES["device"])
                for a in CHOICES["core"] for b in CHOICES["skin"]
                if {"sim_" + a, "sim_" + b} <= eligible
            ]
    return output


def score(runs, observations):
    """Metric track error. Do not use the test split to select an engine."""
    from .engines import TASKS, artifact, read_run

    path = artifact(observations)
    obs = read(path)
    split = obs["split"]
    if (
        split not in ("validation", "test")
        or not isinstance(obs["event"], str)
        or not obs["event"].strip()
    ):
        raise ValueError("Specify event and split (validation or test)")
    if (
        not isinstance(runs, list)
        or not 1 <= len(runs) <= 12
        or (split == "test" and len(runs) != 1)
    ):
        raise ValueError("Use 1-12 validation runs or one frozen test run")
    t = np.asarray(obs["time_s"], float)
    xyz = np.asarray(obs["xyz_m"], float)
    if (
        t.ndim != 1
        or not 3 <= len(t) <= 10000
        or xyz.shape != (len(t), 3)
        or not np.isfinite(xyz).all()
        or not np.isfinite(t).all()
        or t[0] < 0
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Supply strictly ordered timestamps and finite 3D metric positions")
    result = []
    first = None
    for run in runs:
        c, a, digest = read_run(
            run, {task for tasks in TASKS.values() for task in tasks} - {"fit_gravity"}
        )
        meta = read(artifact(run) / "metrics.json")
        tracked = meta.get("tracked", "rigid center")
        times = np.arange(len(a)) / c["hz"]
        if c["task"] != obs["task"] or tracked != obs["tracked"] or t[-1] > times[-1]:
            raise ValueError("Unmatched task, tracked point or time range")
        conditions = {
            k: v for k, v in c.items() if k not in ("engine", "device", "capture", "hz", "steps")
        }
        if first is None:
            first = conditions
        elif conditions != first:
            raise ValueError("Use matched scene parameters and drive")
        predicted = np.column_stack([np.interp(t, times, c0) for c0 in a[:, :3].T])
        errors = np.linalg.norm(predicted - xyz, axis=1)
        result.append(
            {
                "engine": c["engine"],
                "manifest": digest,
                "rmse_m": float(np.sqrt(np.mean(errors**2))),
                "p95_m": float(np.percentile(errors, 95)),
                "end_error_m": float(errors[-1]),
            }
        )
    return {
        "event": obs["event"],
        "split": split,
        "observations_sha256": sha256_file(path),
        "scores": result,
        "best_index": int(np.argmin([s["rmse_m"] for s in result]))
        if split == "validation"
        else None,
    }
