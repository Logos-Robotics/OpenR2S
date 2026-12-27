"""USD Physics export, and optional Isaac Sim 5.x runtime on an equipped host."""

from pathlib import Path


def export(c):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    path = str(Path("scene.usda").absolute())
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(c["hz"])
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(c["steps"])
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(c["gravity"])
    mat = UsdShade.Material.Define(stage, "/World/Contact")
    contact = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    contact.CreateStaticFrictionAttr(c["friction"])
    contact.CreateDynamicFrictionAttr(c["friction"])
    contact.CreateRestitutionAttr(0.0)
    ground = UsdGeom.Cube.Define(stage, "/World/Floor")
    ground.CreateSizeAttr(1.0)
    ground.AddTranslateOp().Set((0.0, 0.0, -0.05))
    ground.AddScaleOp().Set((40.0, 40.0, 0.1))
    if c["task"] == "slide":
        obj = UsdGeom.Cube.Define(stage, "/World/Object")
        obj.CreateSizeAttr(c["radius"] * 2)
    else:
        obj = UsdGeom.Sphere.Define(stage, "/World/Object")
        obj.CreateRadiusAttr(c["radius"])
    obj.AddTranslateOp().Set((0.0, 0.0, c["height"]))
    for shape in (ground, obj):
        prim = shape.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose="physics")
    body = UsdPhysics.RigidBodyAPI.Apply(obj.GetPrim())
    body.CreateVelocityAttr(Gf.Vec3f(c["vx"], 0.0, c["vz"]))
    UsdPhysics.MassAPI.Apply(obj.GetPrim()).CreateDensityAttr(c["density"])
    # USD focal length and aperture are in tenths of a stage unit.
    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.CreateHorizontalApertureAttr(0.36)
    camera.CreateVerticalApertureAttr(0.27)
    camera.CreateFocalLengthAttr(0.30)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
    target = Gf.Vec3d(0.08 if c["task"] == "slide" else 0.0, 0.0, 0.5 * c["height"])
    distance = max(0.65, c["height"] * 1.8, c["radius"] * 5.0)
    eye = target + Gf.Vec3d(0.35, -1.0, 0.48) * distance
    camera.AddTransformOp().Set(
        Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse()
    )
    stage.GetRootLayer().Save()
    del stage
    check = Usd.Stage.Open(path)
    actor = check.GetPrimAtPath("/World/Object")
    if not (
        UsdGeom.Camera.Get(check, "/World/Camera")
        and actor.HasAPI(UsdPhysics.RigidBodyAPI)
        and actor.HasAPI(UsdPhysics.CollisionAPI)
        and check.GetPrimAtPath("/World/Floor").HasAPI(UsdPhysics.CollisionAPI)
        and UsdGeom.GetStageMetersPerUnit(check) == 1.0
        and UsdGeom.GetStageUpAxis(check) == "Z"
    ):
        raise ValueError("USD round trip failed")
    return {"usd_version": list(Usd.GetVersion()), "stage": "scene.usda", "camera": "/World/Camera"}


def solve(c, write_result):
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False, "active_gpu": 0, "physics_gpu": 0})
    try:
        from importlib.metadata import PackageNotFoundError, version

        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleRigidPrim
        from isaacsim.core.utils.stage import open_stage

        info = export(c)
        if not open_stage(str(Path("scene.usda").absolute())):
            raise RuntimeError("Isaac could not open the physics stage")
        app.update()
        world = World(
            physics_dt=1 / c["hz"],
            rendering_dt=1 / c["hz"],
            stage_units_in_meters=1.0,
            backend="numpy",
            device="cpu",
        )
        body = world.scene.add(SingleRigidPrim(prim_path="/World/Object", name="body"))
        world.reset()
        import numpy as np

        body.set_linear_velocity(np.array([c["vx"], 0.0, c["vz"]], dtype=np.float32))
        rows = []
        for i in range(c["steps"] + 1):
            rows.append([*body.get_world_pose()[0], *body.get_linear_velocity()])
            if i < c["steps"]:
                world.step(render=False)
        try:
            release = version("isaacsim-core")
        except PackageNotFoundError:
            release = "unknown"
        write_result(
            "isaac", rows, dict(version=release, device="cpu", solver="Isaac Sim / PhysX", **info)
        )
    finally:
        app.close()
