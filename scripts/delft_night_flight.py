"""Run a scripted Isaac Sim flight over a public Delft street and building map."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.night_scene import CAMERA, STAGE, UAV
from src.night_flight import control, DT

MAP_URL = "https://api.openstreetmap.org/api/0.6/map?bbox=4.3652,52.0085,4.3711,52.0123"
ORIGIN = (52.0102739, 4.3688392)
ROUTE = [
    (0, 0, .12), (0, 0, 31), (-63, 17, 32), (-105, 65, 40),
    (-46, 96, 42), (36, 85, 37), (74, 25, 32), (47, -38, 32),
    (0, 0, 31), (0, 0, .12),
]
PRIORS = {
    "land": (285, .96), "road": (290, .95), "roof": (286, .91),
    "wall": (291, .91), "water": (284, .97), "tree": (283, .98),
    "vehicle": (313, .91), "lamp": (320, .94),
}
RESOLUTION = (320, 256)


def author(stage, map_path):
    from isaacsim.core.experimental.utils.semantics import add_labels
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

    rng = np.random.default_rng(42)
    root = ET.parse(map_path).getroot()
    nodes = {
        node.get("id"): ((float(node.get("lon")) - ORIGIN[1]) * 68550,
                         (float(node.get("lat")) - ORIGIN[0]) * 111200)
        for node in root.findall("node")
    }

    def box(name, xyz, scale, color, label, rotate=0):
        shape = UsdGeom.Cube.Define(stage, f"/World/City/{name}")
        shape.CreateSizeAttr(1)
        shape.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        shape.AddRotateZOp().Set(float(rotate))
        shape.AddScaleOp().Set(Gf.Vec3f(*scale))
        shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        add_labels(shape.GetPrim(), labels=[label])
        return shape

    def mesh(name, points, faces, color, label):
        shape = UsdGeom.Mesh.Define(stage, f"/World/City/{name}")
        shape.CreatePointsAttr([Gf.Vec3f(*point) for point in points])
        shape.CreateFaceVertexCountsAttr([len(face) for face in faces])
        shape.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
        shape.CreateSubdivisionSchemeAttr("none")
        shape.CreateDoubleSidedAttr(True)
        shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        add_labels(shape.GetPrim(), labels=[label])

    ground = box("Ground", (0, 0, -.15), (900, 900, .3), (.11, .14, .10), "land")
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    counters = dict(buildings=0, roads=0, water=0, trees=0, lights=0, vehicles=0)
    road_centers = []
    road_types = {"residential", "secondary", "tertiary", "living_street",
                  "service", "pedestrian", "cycleway", "footway", "unclassified"}
    for way in root.findall("way"):
        tags = {tag.get("k"): tag.get("v") for tag in way.findall("tag")}
        coords = [nodes[node.get("ref")] for node in way.findall("nd")]
        name = way.get("id")
        if len(coords) >= 4 and coords[0] == coords[-1] and (
            tags.get("building") not in (None, "no") or tags.get("natural") == "water"
        ):
            ring = list(dict.fromkeys(coords[:-1]))
            if len(ring) < 3:
                continue
            area = sum(x * v - u * y for (x, y), (u, v) in zip(ring, ring[1:] + ring[:1]))
            if area < 0:
                ring.reverse()
            if tags.get("natural") == "water":
                mesh(f"Water{name}", [(x, y, .026) for x, y in ring],
                     [list(range(len(ring)))], (.035, .085, .11), "water")
                counters["water"] += 1
                continue
            try:
                height = float(tags["height"].split()[0]) if "height" in tags else (
                    3.0 * float(tags.get("building:levels", 3)) + 1.4
                )
            except ValueError:
                height = 10.4
            height = float(np.clip(height, 2.5, 26))
            count = len(ring)
            roof = [(x, y, height) for x, y in ring]
            walls = [[j, (j + 1) % count, (j + 1) % count + count, j + count]
                     for j in range(count)]
            mesh(f"Wall{name}", [(x, y, 0) for x, y in ring] + roof, walls,
                 (.33, .23, .17) + rng.uniform(-.055, .055, 3), "wall")
            mesh(f"Roof{name}", roof, [list(range(count))],
                 (.24, .115, .082) + rng.uniform(-.055, .055, 3), "roof")
            counters["buildings"] += 1
        elif tags.get("highway") in road_types or tags.get("waterway") in {"canal", "river"}:
            water = "waterway" in tags
            width = 13 if water else 2 if tags["highway"] in {"cycleway", "footway"} else 5
            for j, (a, b) in enumerate(zip(coords, coords[1:])):
                dx, dy = np.subtract(b, a)
                length = np.hypot(dx, dy)
                if length < .1:
                    continue
                x, y = (np.asarray(a) + b) / 2
                angle = np.degrees(np.arctan2(dy, dx))
                label = "water" if water else "road"
                color = (.035, .085, .11) if water else (.12, .125, .13)
                box(f"Segment{name}_{j}", (x, y, .018), (length + .3, width, .026), color, label, angle)
                counters["water" if water else "roads"] += 1
                if not water and width == 5 and length > 9 and np.hypot(x, y) < 170:
                    road_centers.append((x, y, angle))

    for node in root.findall("node"):
        tags = {tag.get("k"): tag.get("v") for tag in node.findall("tag")}
        if tags.get("natural") == "tree":
            x, y = nodes[node.get("id")]
            tree = UsdGeom.Sphere.Define(stage, f"/World/City/Tree{node.get('id')}")
            tree.CreateRadiusAttr(1)
            tree.AddTranslateOp().Set(Gf.Vec3d(x, y, 4.1))
            tree.AddScaleOp().Set(Gf.Vec3f(2.1, 2.2, 2.9))
            tree.CreateDisplayColorAttr([Gf.Vec3f(.085, .18, .07)])
            add_labels(tree.GetPrim(), labels=["tree"])
            counters["trees"] += 1

    light_material = UsdShade.Material.Define(stage, "/World/City/LampMaterial")
    shader = UsdShade.Shader.Define(stage, "/World/City/LampMaterial/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(1., .63, .28))
    light_material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    for i, (x, y, angle) in enumerate(road_centers[::4]):
        offset = np.radians(angle + 90)
        x, y = x + 2.5 * np.cos(offset), y + 2.5 * np.sin(offset)
        lamp = box(f"Lamp{i}", (x, y, 5.2), (.33, .33, .20), (.8, .5, .24), "lamp")
        UsdShade.MaterialBindingAPI.Apply(lamp.GetPrim()).Bind(light_material)
        light = UsdLux.SphereLight.Define(stage, f"/World/City/Light{i}")
        light.AddTranslateOp().Set(Gf.Vec3d(x, y, 5))
        light.CreateRadiusAttr(.25)
        light.CreateIntensityAttr(17500)
        light.CreateColorAttr(Gf.Vec3f(1., .68, .37))
        counters["lights"] += 1
    for i, (x, y, angle) in enumerate(sorted(road_centers, key=lambda p: np.hypot(*p[:2]))[:16]):
        box(f"Vehicle{i}", (x, y, .75), (4.2, 1.85, 1.5), (.18, .23, .28), "vehicle", angle)
        counters["vehicles"] += 1
    return counters


def run(app, args):
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from isaacsim.core.experimental.prims import RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager as physics
    from PIL import Image
    from pxr import Gf, UsdGeom
    from src.handoff import relative_thermal_frame

    output = args.output
    output.mkdir(parents=True)
    context = omni.usd.get_context()
    if not context.open_stage(str(STAGE)):
        raise RuntimeError(f"Could not load {STAGE}")
    stage = context.get_stage()
    for prim in list(stage.GetPrimAtPath("/World").GetChildren()):
        if prim.GetName() not in {"Physics", "Quadrotor", "Moonlight"}:
            stage.RemovePrim(prim.GetPath())
    drone_geom = UsdGeom.Xformable(stage.GetPrimAtPath(UAV))
    drone_geom.GetOrderedXformOps()[0].Set(Gf.Vec3d(*ROUTE[0]))
    camera = UsdGeom.Camera.Get(stage, CAMERA)
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(.05, 400))
    camera.GetExposureAttr().Set(1.5)
    # A stabilized gimbal varies heading and pitch independently of body attitude.
    camera.ClearXformOpOrder()
    gimbal = camera.AddTransformOp(opSuffix="gimbal")
    camera.SetResetXformStack(True)
    counters = author(stage, args.map)
    stage.Export(str(output / "scene.usdc"))
    print(counters, flush=True)
    render = rep.create.render_product(CAMERA, RESOLUTION)
    rgb, sem, dist = [
        rep.AnnotatorRegistry.get_annotator(name, init_params=params)
        for name, params in (("rgb", {}), ("semantic_segmentation", {"colorize": False}),
                             ("distance_to_camera", {}))
    ]
    for annotator in (rgb, sem, dist):
        annotator.attach([render])
    rep.orchestrator.set_capture_on_play(False)
    physics.set_physics_dt(DT)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    app.update()
    timeline.set_auto_update(False)
    timeline.commit_silently()
    drone = RigidPrim(UAV)
    tick = 0
    frame = 0
    total_distance = 0.
    environment = dict(band_um=[8, 14], reflected_kelvin=280., air_kelvin=285., extinction_per_m=.003)
    previous = np.array(ROUTE[0])
    reached = []

    def capture(position, heading, pitch, leg):
        nonlocal frame
        eye = position + [0, 0, -.21]
        aim = eye + [np.cos(heading), np.sin(heading), -np.tan(np.radians(pitch))]
        transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*aim), Gf.Vec3d(0, 0, 1)).GetInverse()
        gimbal.Set(transform)
        rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
        color = np.asarray(rgb.get_data())[..., :3].copy()
        segmentation = sem.get_data()
        raw = np.asarray(segmentation["data"]).squeeze()
        depth = np.asarray(dist.get_data()).squeeze().copy()
        labels = segmentation["info"]["idToLabels"]
        if isinstance(labels, str):
            labels = json.loads(labels)
        ids = np.zeros(raw.shape, np.uint8)
        for key, value in labels.items():
            label = value.get("class") if isinstance(value, dict) else None
            if label in PRIORS:
                ids[raw == int(key)] = list(PRIORS).index(label) + 1
        if color.shape != (*RESOLUTION[::-1], 3) or not np.any(ids):
            raise RuntimeError(f"Invalid annotated render at frame {frame}")
        depth[ids == 0] = 0
        materials = [
            dict(id=i, temperature_prior_kelvin=k, emissivity_prior=e)
            for i, (k, e) in enumerate([(279., 1.), *PRIORS.values()])
        ]
        pose = dict(position_m=eye.tolist(), camera_to_world_rotation=[list(row)[:3] for row in list(transform)[:3]])
        reference, _ = relative_thermal_frame(color, depth, ids, pose, environment, materials)
        key = f"{frame:04d}"
        Image.fromarray(color).save(output / f"{key}.png")
        np.savez_compressed(output / f"{key}.npz", reference=reference, ids=ids, depth_m=depth)
        frame += 1
        return dict(id=key, sim_s=tick*DT, leg=leg, pitch=pitch, heading_rad=heading,
                    position_m=position.tolist(), camera_to_world_usd=[list(row) for row in transform])

    interval = round(args.interval / DT)
    with (output / "frames.jsonl").open("w") as manifest, (output / "flight.csv").open("w") as log:
        log.write("tick,leg,x_m,y_m,z_m,speed_m_s\n")
        for leg, target_list in enumerate(ROUTE[1:], 1):
            target = np.array(target_list)
            start_tick = tick
            for _ in range(round(90 / DT)):
                pos, rotation = drone.get_world_poses()
                vel, angular = drone.get_velocities()
                position, quaternion, speed, omega = (buf.numpy()[0] for buf in (pos, rotation, vel, angular))
                if not np.isfinite(position).all() or position[2] > 52 or position[2] < -.1:
                    raise RuntimeError(f"Flight envelope exceeded at {position}")
                total_distance += np.linalg.norm(position - previous)
                previous = position.copy()
                if np.linalg.norm(position - target) < (.09 if leg == 9 else .6) and np.linalg.norm(speed) < .4:
                    reached.append(dict(leg=leg, sim_s=tick*DT, position_m=position.tolist()))
                    print(reached[-1], flush=True)
                    break
                if tick % interval == 0 and position[2] >= 10:
                    angle = np.arctan2(-position[1] + 18, -position[0] - 12)
                    pitch = 56 + 16 * np.sin(tick * DT / 15)
                    record = capture(position, float(angle), float(pitch), leg)
                    manifest.write(json.dumps(record) + "\n")
                    manifest.flush()
                offset = target - position
                distance = np.linalg.norm(offset)
                local_target = position + offset * min(1., 5. / max(distance, 1e-6))
                force, torque, _ = control(position, quaternion, speed, omega, local_target)
                drone.apply_forces_and_torques_at_pos(forces=[force], torques=[torque])
                physics.step()
                tick += 1
                if tick % 6 == 0:
                    log.write(f"{tick},{leg},{position[0]},{position[1]},{position[2]},{np.linalg.norm(speed)}\n")
            else:
                raise RuntimeError(f"Leg {leg} timed out at {position}, elapsed {(tick-start_tick)*DT}")
    for _ in range(round(.6/DT)):
        physics.step()
    final, _ = drone.get_world_poses()
    settled = final.numpy()[0]
    if np.linalg.norm(settled - ROUTE[-1]) > .2:
        raise RuntimeError(f"Unexpected touchdown {settled}")
    settings = dict(map_url=MAP_URL, map_sha256=hashlib.sha256(args.map.read_bytes()).hexdigest(),
                    map_license="ODbL, © OpenStreetMap contributors", origin_lat_lon=ORIGIN,
                    route=ROUTE, scene_objects=counters, resolution=RESOLUTION, capture_interval_s=args.interval,
                    flight_seconds=tick*DT, path_length_m=total_distance, reached=reached, frames=frame,
                    touchdown=settled.tolist(), priors=PRIORS, environment=environment, radiometric=False)
    (output / "flight.json").write_text(json.dumps(settings, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=5.)
    args = parser.parse_args()
    if not args.map.is_file() or args.output.exists() or args.interval < DT:
        parser.error("Provide an existing map, a fresh output path and a positive capture interval")
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "renderer": "RaytracedLighting",
                         "create_new_stage": False, "disable_viewport_updates": True})
    code = 1
    try:
        run(app, args)
        code = 0
    except Exception:
        traceback.print_exc(file=sys.__stderr__)
    finally:
        app.close(exit_code=code)
    return code


if __name__ == "__main__":
    sys.exit(main())
