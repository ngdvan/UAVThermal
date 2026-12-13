"""Fly a scripted PhysX quadrotor and render synchronized CUDA ThermalGen pairs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.night_scene import CAMERA, HOME, STAGE, UAV

RESOLUTION = (320, 256)


def save_pair(model, output, rgb, record):
    from PIL import Image

    start = time.monotonic()
    thermal = model(rgb)
    record["inference_ms"] = round(1000 * (time.monotonic() - start), 2)
    rgb_image, thermal_image = Image.fromarray(rgb), Image.fromarray(thermal)
    key = f"{record['frame']:05d}.png"
    rgb_image.save(output / "rgb" / key)
    thermal_image.save(output / "thermal" / key)
    pair = Image.new("RGB", (2 * RESOLUTION[0], RESOLUTION[1]))
    pair.paste(rgb_image, (0, 0))
    pair.paste(thermal_image, (RESOLUTION[0], 0))
    pair.save(output / "comparison" / key)
    record["comparison"] = f"comparison/{key}"
    return record


def flight(app, args):
    import numpy as np
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from isaacsim.core.experimental.prims import RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager as physics
    from pxr import UsdGeom
    from src.night_flight import DT, WAYPOINTS, control
    from src.night_thermal import MODEL_REVISION, SOURCE_REVISION, ThermalGenerator

    output = args.output
    for folder in ("rgb", "thermal", "comparison"):
        (output / folder).mkdir(parents=True)
    context = omni.usd.get_context()
    if not context.open_stage(str(STAGE)):
        raise RuntimeError(f"Could not open {STAGE}")
    stage = context.get_stage()
    camera = stage.GetPrimAtPath(CAMERA)
    if args.gui:
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
        if viewport:
            viewport.set_active_camera(CAMERA)
    render = rep.create.render_product(CAMERA, RESOLUTION)
    annotator = rep.AnnotatorRegistry.get_annotator("rgb")
    annotator.attach([render])
    rep.orchestrator.set_capture_on_play(False)
    physics.set_physics_dt(DT)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    app.update()
    timeline.set_auto_update(False)
    timeline.commit_silently()
    drone = RigidPrim(UAV)

    def capture():
        rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=False)
        rgba = np.asarray(annotator.get_data())
        if rgba.shape[:2] != RESOLUTION[::-1] or rgba.ndim != 3 or rgba.shape[2] < 3:
            raise RuntimeError(f"Unexpected RGB buffer {rgba.shape}")
        return rgba[..., :3].copy()

    def state():
        positions, orientations = drone.get_world_poses()
        linear, angular = drone.get_velocities()
        return tuple(a.numpy()[0].copy() for a in (positions, orientations, linear, angular))

    captures = 0
    skipped = 0
    records = []
    reached = []
    tick = 0
    max_altitude = 0.
    pending = None
    capture_ticks = max(1, round(1 / (args.capture_hz * DT)))
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="thermal") as worker:
        model = worker.submit(ThermalGenerator, steps=args.ode_steps, seed=args.seed).result()
        warm = capture()
        worker.submit(model, warm).result()
        start = time.monotonic()

        with (output / "flight.csv").open("w", newline="") as log:
            writer = csv.writer(log)
            writer.writerow(("step", "sim_s", "phase", "x_m", "y_m", "z_m", "speed_m_s", "rotor_0_N", "rotor_1_N", "rotor_2_N", "rotor_3_N"))
            for waypoint, (phase, point) in enumerate(WAYPOINTS):
                target = np.array(point)
                for _ in range(round(11 / DT)):
                    position, orientation, velocity, omega = state()
                    speed = np.linalg.norm(velocity)
                    if not np.all(np.isfinite(position)) or position[2] > 15 or position[2] < -.25:
                        raise RuntimeError(f"Quadrotor left the flight envelope: {position}")
                    if np.linalg.norm(position - target) < (.09 if phase == "land" else .30) and speed < .35:
                        reached.append({"phase": phase, "step": tick, "position_m": position.tolist()})
                        print(f"Reached {phase} waypoint {waypoint} at {tick * DT:.2f}s: {position}", flush=True)
                        break
                    force, torque, motors = control(position, orientation, velocity, omega, target)
                    drone.apply_forces_and_torques_at_pos(forces=[force], torques=[torque])
                    physics.step()
                    tick += 1
                    max_altitude = max(max_altitude, float(position[2]))
                    writer.writerow((tick - 1, round((tick - 1) * DT, 6), phase, *position, speed, *motors))
                    if pending is not None and pending.done():
                        records.append(pending.result())
                        pending = None
                    if tick % capture_ticks == 0:
                        if pending is not None:
                            skipped += 1
                        else:
                            rgb = capture()
                            current, quaternion, _, _ = state()
                            matrix = UsdGeom.Xformable(camera).ComputeLocalToWorldTransform(0)
                            record = {
                                "frame": captures, "step": tick, "sim_s": round(tick * DT, 6),
                                "phase": phase, "position_m": current.tolist(),
                                "orientation_wxyz": quaternion.tolist(),
                                "camera_to_world_usd": [list(row) for row in matrix],
                            }
                            pending = worker.submit(save_pair, model, output, rgb, record)
                            captures += 1
                    elif args.gui and tick % 4 == 0:
                        app.update()
                    remaining = start + tick * DT - time.monotonic()
                    if remaining > 0:
                        time.sleep(remaining)
                else:
                    raise RuntimeError(f"Timed out at {phase} waypoint {waypoint}: {position}")
            for _ in range(round(.6 / DT)):
                physics.step()
                tick += 1
                position, _, velocity, _ = state()
                writer.writerow((tick, round(tick * DT, 6), "disarmed", *position, np.linalg.norm(velocity), 0, 0, 0, 0))
                remaining = start + tick * DT - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
        if pending is not None:
            records.append(pending.result())

    elapsed = time.monotonic() - start
    if np.linalg.norm(position - HOME) > .25 or abs(position[2] - HOME[2]) > .025 or np.linalg.norm(velocity) > .08:
        raise RuntimeError(f"Disarmed quadrotor did not settle on the landing pad: {position}, {velocity}")
    if len(records) < 2 or captures != len(records):
        raise RuntimeError("Expected multiple complete synchronized frame pairs")
    with (output / "frames.jsonl").open("w") as manifest:
        for record in records:
            manifest.write(json.dumps(record) + "\n")
    settings = {
        "checkpoint_revision": MODEL_REVISION, "source_revision": SOURCE_REVISION,
        "device": str(model.device), "model_size_hw": model.size, "resolution": RESOLUTION,
        "seed": args.seed, "solver": "fixed Euler", "ode_steps": args.ode_steps,
        "radiometric": False, "physics_hz": round(1 / DT), "physics_steps": tick,
        "requested_camera_hz": args.capture_hz, "paired_frames": len(records),
        "skipped_busy": skipped, "simulation_seconds": tick * DT, "elapsed_seconds": elapsed,
        "paired_fps": len(records) / elapsed, "max_altitude_m": max_altitude,
        "median_inference_ms": float(np.median([r["inference_ms"] for r in records])),
        "waypoints_reached": reached, "touchdown_position_m": position.tolist(),
    }
    (output / "summary.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(json.dumps(settings, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/night-flight")
    parser.add_argument("--capture-hz", type=float, default=4.0)
    parser.add_argument("--ode-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--build-scene", action="store_true", help="Author the USD and exit")
    args = parser.parse_args()
    if not 0 < args.capture_hz <= 30 or not 1 <= args.ode_steps <= 50:
        parser.error("Capture rate must be in (0, 30] Hz and ODE steps in [1, 50]")
    if not args.build_scene and args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    from isaacsim import SimulationApp

    app = SimulationApp({
        "headless": not args.gui, "renderer": "RaytracedLighting",
        "create_new_stage": False, "disable_viewport_updates": not args.gui,
    })
    exit_code = 1
    try:
        if args.build_scene:
            from pxr import Usd
            from src.night_scene import author

            stage = Usd.Stage.CreateInMemory()
            author(stage)
            if not stage.Export(str(STAGE)):
                raise RuntimeError(f"Could not export {STAGE}")
            print(f"Exported {STAGE}", flush=True)
        else:
            flight(app, args)
        exit_code = 0
    except Exception:
        traceback.print_exc(file=sys.__stderr__)
        raise
    finally:
        app.close(exit_code=exit_code)


if __name__ == "__main__":
    main()
