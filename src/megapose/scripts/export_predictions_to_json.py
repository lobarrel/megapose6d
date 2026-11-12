"""
Script to extract pose predictions from a MegaPose results.pth.tar file and
save them as JSON.

The results.pth.tar file is a dict containing a "predictions" entry, which maps
prediction keys (e.g. "final", "coarse", "refiner/final") to
PandasTensorCollection objects. Each collection has an `infos` DataFrame
(scene_id, view_id, label, ...) and a `poses` tensor of 4x4 TCO matrices
(object-to-camera).

For each prediction we export the label, scene_id, view_id, the full 4x4 pose
matrix, plus the pose decomposed into a quaternion ([x, y, z, w]) and a
translation ([x, y, z]).
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R


DEFAULT_RESULTS_PATH = Path("local_data/results/h2a_tele_1/results.pth.tar")
DEFAULT_PREDICTION_KEY = "final"


def pose_to_quaternion_translation(pose_matrix: np.ndarray):
    """Convert a 4x4 pose matrix to a quaternion ([x, y, z, w]) and translation."""
    rotation = R.from_matrix(pose_matrix[:3, :3])
    quaternion = rotation.as_quat()  # [x, y, z, w]
    translation = pose_matrix[:3, 3]
    return quaternion, translation


def _to_python(value: Any) -> Any:
    """Convert numpy/torch scalar types to native python for JSON serialization."""
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.tolist()
    return value


def extract_predictions(predictions) -> List[Dict[str, Any]]:
    """Extract label, ids and pose (matrix, quaternion, translation) per instance."""
    infos = predictions.infos
    extra_cols = [c for c in infos.columns if c not in ("scene_id", "view_id", "label")]

    records: List[Dict[str, Any]] = []
    for idx in range(len(predictions)):
        row = infos.iloc[idx]
        pose = predictions.poses[idx]
        pose_np = pose.numpy() if isinstance(pose, torch.Tensor) else np.asarray(pose)
        pose_np = pose_np.astype(np.float64)

        quaternion, translation = pose_to_quaternion_translation(pose_np)

        record: Dict[str, Any] = {
            "label": _to_python(row["label"]),
            "scene_id": _to_python(row["scene_id"]),
            "view_id": _to_python(row["view_id"]),
            "TCO": pose_np.tolist(),
            "quaternion_xyzw": quaternion.tolist(),
            "translation_xyz": translation.tolist(),
        }

        for col in extra_cols:
            record[col] = _to_python(row[col])

        records.append(record)

    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract pose predictions from a results.pth.tar file and save as JSON."
    )
    parser.add_argument(
        "--results-path",
        type=Path,
        default=DEFAULT_RESULTS_PATH,
        help="Path to the results.pth.tar file.",
    )
    parser.add_argument(
        "--prediction-key",
        type=str,
        default=DEFAULT_PREDICTION_KEY,
        help="Which prediction set to export (e.g. 'final', 'coarse').",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (defaults to '<prediction_key>_predictions.json' "
        "next to the results file).",
    )
    args = parser.parse_args()

    results_path: Path = args.results_path
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")

    print(f"Loading results from: {results_path}")
    results = torch.load(results_path, map_location="cpu")

    if not isinstance(results, dict) or "predictions" not in results:
        keys = list(results.keys()) if isinstance(results, dict) else type(results)
        raise ValueError(
            f"Could not find 'predictions' in {results_path}. Available: {keys}"
        )

    all_predictions = results["predictions"]
    if args.prediction_key not in all_predictions:
        raise ValueError(
            f"Prediction key '{args.prediction_key}' not found. "
            f"Available keys: {list(all_predictions.keys())}"
        )

    predictions = all_predictions[args.prediction_key]
    print(f"Extracting {len(predictions)} predictions for key '{args.prediction_key}'...")
    records = extract_predictions(predictions)

    output_path = args.output
    if output_path is None:
        safe_key = args.prediction_key.replace("/", "_")
        output_path = results_path.parent / f"{safe_key}_predictions.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "results_path": str(results_path),
        "prediction_key": args.prediction_key,
        "num_predictions": len(records),
        "pose_convention": "TCO (object-to-camera), 4x4 row-major; "
        "quaternion in [x, y, z, w] order",
        "predictions": records,
    }

    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved {len(records)} predictions to: {output_path}")


if __name__ == "__main__":
    main()
