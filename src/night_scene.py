"""Author the compact, self-contained night inspection stage."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "scenes/night_env.usd"
UAV = "/World/Quadrotor"
CAMERA = f"{UAV}/Camera"
MASS = 1.2
INERTIA = (.025, .025, .045)
HOME = (-5., -5., .12)


def author(stage):
    import numpy as np
    import trimesh
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    physics = UsdPhysics.Scene.Define(stage, "/World/Physics")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)

    def box(path, xyz, size, color, collision=False):
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(1)
        shape.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        shape.AddScaleOp().Set(Gf.Vec3f(*size))
        shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if collision:
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        return shape

    def import_glb(name, asset, xyz, scale):
        model = trimesh.load_scene(ROOT / "scenes/assets" / asset)
        for i, part in enumerate(model.dump()):
            vertices = np.asarray(part.vertices)[:, [0, 2, 1]] * [scale, -scale, scale] + xyz
            mesh = UsdGeom.Mesh.Define(stage, f"/World/{name}/Mesh{i}")
            mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in vertices])
            mesh.CreateFaceVertexCountsAttr([3] * len(part.faces))
            mesh.CreateFaceVertexIndicesAttr(part.faces.ravel().tolist())
            mesh.CreateSubdivisionSchemeAttr("none")
            color = part.visual.material.main_color[:3] / 255
            mesh.CreateDisplayColorAttr([Gf.Vec3f(*color.tolist())])

    box("/World/Ground", (0, 0, -.16), (42, 42, .32), (.16, .19, .16), True)
    box("/World/Road", (0, 0, .012), (7, 37, .02), (.105, .115, .13))
    for i, y in enumerate(range(-15, 16, 3)):
        box(f"/World/RoadStripe{i}", (0, y, .029), (.14, 1.2, .01), (.73, .60, .31))
    box("/World/LandingPad", (-5, -5, .011), (2, 2, .02), (.26, .32, .35))
    import_glb("HouseWest", "casa_simples.glb", (-7, 1, .03), 3)
    import_glb("HouseEast", "casa_simples.glb", (6, 3.5, .03), 3)
    import_glb("Hillside", "morro.glb", (11, 9, .03), 6)
    # Low ambient moonlight plus several localized warm pools of light.
    dome = UsdLux.DomeLight.Define(stage, "/World/Moonlight")
    dome.CreateIntensityAttr(95.)
    dome.CreateColorAttr(Gf.Vec3f(.64, .75, 1))
    emission = UsdShade.Material.Define(stage, "/World/LampMaterial")
    shader = UsdShade.Shader.Define(stage, "/World/LampMaterial/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, .63, .28))
    emission.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    for i, (x, y) in enumerate(((-3.7, -4), (3.7, 0), (-3.7, 5), (3.7, 9))):
        box(f"/World/Pole{i}", (x, y, 1.65), (.12, .12, 3.3), (.18, .19, .20))
        lamp = box(f"/World/Lamp{i}", (x, y, 3.3), (.31, .27, .16), (.80, .65, .35))
        UsdShade.MaterialBindingAPI.Apply(lamp.GetPrim()).Bind(emission)
        light = UsdLux.SphereLight.Define(stage, f"/World/Streetlight{i}")
        light.AddTranslateOp().Set(Gf.Vec3d(x, y, 3.10))
        light.CreateRadiusAttr(.22)
        light.CreateIntensityAttr(12000)
        light.CreateColorAttr(Gf.Vec3f(1, .69, .37))

    drone = UsdGeom.Xform.Define(stage, UAV)
    drone.AddTranslateOp().Set(Gf.Vec3d(*HOME))
    drone.AddOrientOp().Set(Gf.Quatf(1))
    UsdPhysics.RigidBodyAPI.Apply(drone.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(drone.GetPrim())
    mass.CreateMassAttr(MASS)
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*INERTIA))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0))
    box(f"{UAV}/Body", (0, 0, 0), (.29, .36, .24), (.10, .20, .32), True)
    for i, (x, y) in enumerate(((.23, .23), (-.23, .23), (-.23, -.23), (.23, -.23))):
        arm = box(f"{UAV}/Arm{i}", (x/2, y/2, .045), (.31, .038, .045), (.12, .14, .17))
        arm.AddRotateZOp().Set(float(np.degrees(np.arctan2(y, x))))
        rotor = UsdGeom.Cylinder.Define(stage, f"{UAV}/Rotor{i}")
        rotor.CreateRadiusAttr(.105)
        rotor.CreateHeightAttr(.025)
        rotor.AddTranslateOp().Set(Gf.Vec3d(x, y, .079))
        rotor.CreateDisplayColorAttr([Gf.Vec3f(.28, .31, .34)])

    camera = UsdGeom.Camera.Define(stage, CAMERA)
    camera.CreateFocalLengthAttr(15.)
    camera.CreateHorizontalApertureAttr(24.)
    camera.CreateVerticalApertureAttr(19.2)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.05, 100))
    camera.CreateExposureAttr(.25)
    transform = Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(0, .26, -.10), Gf.Vec3d(0, 1, -1.15), Gf.Vec3d(0, 0, 1)
    ).GetInverse()
    camera.AddTransformOp().Set(transform)
