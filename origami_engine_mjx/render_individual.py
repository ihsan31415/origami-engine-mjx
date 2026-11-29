#!/usr/bin/env python3
"""Run and render one individual crease configuration with origami-engine-mjx."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import submodules directly (not names from the package root): ``__init__``
# imports this module, so root-level imports would be circular.
from origami_engine_mjx.constants import VIB_AMP_X, VIB_AMP_Z, VIB_FREQ
from origami_engine_mjx.engine import OrigamiEngine
from origami_engine_mjx.rendering import render_video
from origami_engine_mjx.serialization import load_creases_from_json
from origami_engine_mjx.types import Crease

OUTPUT_VIDEO = Path.cwd() / "individual_simulation.mp4"
OUTPUT_REPORT = Path.cwd() / "render_report.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render one MJX origami simulation")
    parser.add_argument("--backend", choices=("jax", "warp"), default="jax")
    parser.add_argument("--creases", type=Path, default=None, help="Crease JSON file")
    parser.add_argument("--duration", type=float, default=1.0)
    parser.add_argument("--fold-duration", type=float, default=0.4)
    parser.add_argument("--record-every", type=int, default=2)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--camera", default="default")
    parser.add_argument("--views", default=None)
    parser.add_argument("--plot", default=None, help="x, y, z, xyz, or none")
    parser.add_argument("--trajectory", nargs=3, type=float, default=(1.0, 0.0, 0.0))
    parser.add_argument("--vibrate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path, default=OUTPUT_VIDEO)
    parser.add_argument("--report", type=Path, default=OUTPUT_REPORT)
    return parser.parse_args()


def render_individual(
    creases=None,
    *,
    backend="jax",
    crease_source=None,
    duration=1.0,
    fold_duration=0.4,
    record_every=2,
    fps=24,
    width=720,
    height=720,
    camera="default",
    views=None,
    plot=None,
    trajectory=(1.0, 0.0, 0.0),
    vibrate=True,
    output=None,
    report=None,
):
    """Simulate and render one crease configuration.

    Returns a dictionary containing the SimulationResult, rendered video path,
    report path, displacement, and timing information.
    """
    if creases is None:
        creases = [
            Crease((0.2, 0.0), (0.5, 0.5), -0.7853981633974483),
            Crease((0.5, 0.5), (0.8, 0.0), -0.7853981633974483),
        ]
        crease_source = crease_source or "built_in_tiny_two_crease_pattern"
    else:
        creases = load_creases_from_json(creases) if isinstance(creases, (str, Path)) else creases
        crease_source = crease_source or (
            str(Path(creases).resolve()) if isinstance(creases, (str, Path)) else "provided_creases"
        )

    engine = OrigamiEngine(backend=backend)

    t0 = time.perf_counter()
    result = engine.run(
        creases,
        duration=duration,
        fold_duration=fold_duration,
        vibrate=vibrate,
        amp_x=VIB_AMP_X,
        amp_z=VIB_AMP_Z,
        freq_hz=VIB_FREQ,
        record=True,
        record_every=record_every,
        jit=True,
    )
    elapsed = time.perf_counter() - t0

    direction = np.asarray(trajectory, dtype=float)
    if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) == 0:
        raise ValueError("trajectory must contain three finite numbers and have non-zero length")
    direction = direction / np.linalg.norm(direction)
    displacement = float(np.dot(result.final_centroid - result.initial_centroid, direction[:2]))

    output = Path.cwd() / "individual_simulation.mp4" if output is None else Path(output)
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    video_path = render_video(
        result,
        output,
        camera=camera,
        views=views,
        plot=None if plot in (None, "none") else plot,
        resolution=(width, height),
        fps=fps,
        excitation={
            "freq_hz": VIB_FREQ,
            "amp_x": VIB_AMP_X,
            "amp_z": VIB_AMP_Z,
            "vibrate": vibrate,
        },
        overlay_extra=f"backend={engine.backend_name}",
    )

    report_data = {
        "crease_configuration": crease_source,
        "backend": engine.backend_name,
        "device": engine.device_info(),
        "duration": duration,
        "fold_duration": fold_duration,
        "record_every": record_every,
        "trajectory": direction.tolist(),
        "initial_centroid": result.initial_centroid.tolist(),
        "final_centroid": result.final_centroid.tolist(),
        "forward_displacement": displacement,
        "simulation_seconds": elapsed,
        "recorded_frames": len(result.extra["trajectory"]["time"]),
        "video_path": str(video_path),
        "video_exists": video_path.exists(),
    }

    report_path = Path.cwd() / "render_report.json" if report is None else Path(report)
    report_path = report_path.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report_data, indent=2) + "\n")

    return {
        "result": result,
        "report": report_data,
        "video_path": video_path,
        "report_path": report_path,
    }


def main() -> None:
    args = parse_args()
    crease_source = str(args.creases.resolve()) if args.creases is not None else None

    response = render_individual(
        creases=args.creases,
        backend=args.backend,
        crease_source=crease_source,
        duration=args.duration,
        fold_duration=args.fold_duration,
        record_every=args.record_every,
        fps=args.fps,
        width=args.width,
        height=args.height,
        camera=args.camera,
        views=args.views,
        plot=args.plot,
        trajectory=args.trajectory,
        vibrate=args.vibrate,
        output=args.output,
        report=args.report,
    )

    print(json.dumps(response["report"], indent=2))
    print(f"video_exists={response['video_path'].exists()} path={response['video_path']}")


__all__ = ["main", "parse_args", "render_individual"]
