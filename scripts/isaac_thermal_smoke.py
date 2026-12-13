"""Capture a procedural aerial scene with Isaac Sim and generate relative LWIR PNGs."""

import argparse
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
RESOLUTION = (320, 256)
PRIORS = {"ground": (291, .96), "shed": (285, .84), "heater": (308, .92)}


def relative_lwir(ids, labels, depth, heating):
    import numpy as np
    from src.scene import band_radiance

    # Infinite background distances have no modeled atmospheric path.
    transmission = np.exp(-.025 * np.where(np.isfinite(depth), depth, 0))
    radiance = np.full(depth.shape, band_radiance(np.array(280.)))
    for label, (kelvin, emissivity) in PRIORS.items():
        mask = ids == labels[label]
        temperature = kelvin + heating if label == "heater" else kelvin
        emitted = emissivity * band_radiance(np.array(float(temperature)))
        reflected = (1 - emissivity) * band_radiance(np.array(281.))
        radiance[mask] = (
            transmission[mask] * (emitted + reflected)
            + (1 - transmission[mask]) * band_radiance(np.array(290.))
        )
    low, high = band_radiance(np.array([272., 332.]))
    return np.clip((radiance - low) / (high - low), 0, 1)


def capture(output):
    from isaacsim import SimulationApp

    app = SimulationApp({
        "headless": True, "renderer": "RaytracedLighting",
        "create_new_stage": False, "disable_viewport_updates": True,
    })
    started = time.monotonic()
    exit_code = 1
    try:
        import numpy as np
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from PIL import Image
        from isaacsim.core.experimental.utils.semantics import add_labels
        from pxr import Gf, UsdGeom, UsdLux

        context = omni.usd.get_context()
        context.new_stage()
        stage = context.get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.Xform.Define(stage, "/World")
        for label, position, scale, color in (
            ("ground", (0, 0, -.1), (24, 24, .1), (.26, .32, .22)),
            ("shed", (1.6, .8, 1.1), (1.3, 1.2, 1.1), (.29, .41, .55)),
            ("heater", (-1.5, -.4, .55), (.65, .65, .55), (.55, .32, .21)),
        ):
            cube = UsdGeom.Cube.Define(stage, f"/World/{label}")
            cube.AddTranslateOp().Set(Gf.Vec3d(*position))
            cube.AddScaleOp().Set(Gf.Vec3f(*scale))
            cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            add_labels(cube.GetPrim(), labels=[label])

        light = UsdLux.DomeLight.Define(stage, "/World/Light")
        camera = UsdGeom.Camera.Define(stage, "/World/Camera")
        camera.CreateFocalLengthAttr(22)
        camera.CreateHorizontalApertureAttr(24)
        camera.CreateVerticalApertureAttr(24 * RESOLUTION[1] / RESOLUTION[0])
        camera.CreateClippingRangeAttr(Gf.Vec2f(.1, 100))
        camera_transform = camera.AddTransformOp()
        product = rep.create.render_product(str(camera.GetPath()), RESOLUTION)
        rgb, semantics, distance = [
            rep.AnnotatorRegistry.get_annotator(name, init_params=params)
            for name, params in (
                ("rgb", {}), ("semantic_segmentation", {"colorize": False}),
                ("distance_to_camera", {}),
            )
        ]
        for annotator in (rgb, semantics, distance):
            annotator.attach([product])
        rep.orchestrator.set_capture_on_play(False)
        omni.timeline.get_timeline_interface().play()
        app.update()

        for view, position in enumerate(((7, -9, 10), (-7, -9, 10))):
            transform = Gf.Matrix4d().SetLookAt(
                Gf.Vec3d(*position), Gf.Vec3d(0, 0, 0), Gf.Vec3d(0, 0, 1)
            ).GetInverse()
            camera_transform.Set(transform)
            daylight_proxy = None
            for illumination, intensity in (("bright", 1200), ("dim", 120)):
                light.CreateIntensityAttr().Set(intensity)
                rep.orchestrator.step(rt_subframes=8, delta_time=0.0, pause_timeline=False)
                rgba = np.asarray(rgb.get_data())
                segmentation = semantics.get_data()
                ids = np.asarray(segmentation["data"]).squeeze()
                depth = np.asarray(distance.get_data()).squeeze()
                shape = RESOLUTION[::-1]
                if rgba.shape[:2] != shape or ids.shape != shape or depth.shape != shape:
                    raise RuntimeError(f"Expected {shape} buffers, got RGB {rgba.shape}, IDs {ids.shape}, depth {depth.shape}")
                id_to_labels = segmentation["info"]["idToLabels"]
                if isinstance(id_to_labels, str):
                    id_to_labels = json.loads(id_to_labels)
                labels = {
                    value["class"]: int(key) for key, value in id_to_labels.items()
                    if isinstance(value, dict) and value.get("class") in PRIORS
                }
                for label in PRIORS:
                    if label not in labels or not np.any(ids == labels[label]):
                        raise RuntimeError(f"Required semantic class is absent from frame: {label}")
                if not np.all(np.isfinite(depth[np.isin(ids, list(labels.values()))])):
                    raise RuntimeError("Expected finite camera distance for all labeled surfaces")

                cold = relative_lwir(ids, labels, depth, 0)
                warm = relative_lwir(ids, labels, depth, 18)
                heater_mask = ids == labels["heater"]
                if not np.all(warm[heater_mask] > cold[heater_mask]):
                    raise RuntimeError("Heating failed to increase heater pixels")
                np.testing.assert_array_equal(warm[~heater_mask], cold[~heater_mask])
                if illumination == "bright":
                    daylight_proxy = cold
                else:
                    np.testing.assert_allclose(cold, daylight_proxy, atol=1e-5, rtol=0)

                prefix = output / f"view-{view}-{illumination}"
                Image.fromarray(rgba[..., :3]).save(f"{prefix}-rgb.png")
                np.savez_compressed(f"{prefix}-geometry.npz", semantic_ids=ids, distance_m=depth)
                for heating, proxy in ((0, cold), (18, warm)):
                    Image.fromarray(np.rint(proxy * 255).astype(np.uint8)).save(
                        f"{prefix}-heat-{heating}-white-hot.png"
                    )
                metadata = {
                    "camera_to_world_usd": [list(row) for row in transform],
                    "position_m": position, "resolution": RESOLUTION, "semantic_ids": labels,
                    "material_priors_kelvin_emissivity": PRIORS, "dome_intensity": intensity,
                    "heater_offsets_kelvin": [0, 18], "band_um": [8, 14], "radiometric": False,
                    "mapping_blackbody_kelvin": [272, 332], "source": "procedural Isaac Sim USD scene",
                }
                Path(f"{prefix}.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Validated 8 thermal proxies in {time.monotonic() - started:.2f} s")
        exit_code = 0
    except Exception:
        traceback.print_exc(file=sys.__stderr__)
        raise
    finally:
        app.close(exit_code=exit_code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    capture(args.output)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
