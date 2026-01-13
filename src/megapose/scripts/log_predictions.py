"""
Script to load predictions from results.pth.tar and write them to a log file.

This script reads the predictions from a results file and writes them in a
human-readable format to a log file.
"""

# Standard Library
import argparse
from pathlib import Path
from typing import Dict, Optional

# Third Party
import numpy as np
import torch

# MegaPose
from megapose.config import LOCAL_DATA_DIR, RESULTS_DIR
from megapose.utils.logging import get_logger, set_logging_level

logger = get_logger(__name__)


def log_predictions(
    results_path: Path,
    output_log_path: Optional[Path] = None,
    method: str = "final",
) -> None:
    """
    Load predictions from results.pth.tar and write them to a log file.
    
    Args:
        results_path: Path to the results.pth.tar file
        output_log_path: Path to the output log file. If None, uses results_path.parent / "predictions.log"
        method: Which prediction method to log (e.g., "final", "coarse", "refiner/iteration=5")
    """
    logger.info(f"Loading results from: {results_path}")
    
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")
    
    # Load results
    results = torch.load(results_path, map_location="cpu")
    
    if "predictions" not in results:
        raise ValueError("Results file does not contain 'predictions' key")
    
    predictions_dict = results["predictions"]
    
    logger.info(f"Available prediction methods: {list(predictions_dict.keys())}")
    
    if method not in predictions_dict:
        raise ValueError(
            f"Method '{method}' not found in predictions. "
            f"Available methods: {list(predictions_dict.keys())}"
        )
    
    predictions = predictions_dict[method]
    
    logger.info(f"Loaded {len(predictions)} predictions for method '{method}'")
    
    # Determine output path
    if output_log_path is None:
        output_log_path = results_path.parent / "predictions.log"
    
    output_log_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Sort predictions by scene_id
    if "scene_id" in predictions.infos.columns:
        sorted_indices = predictions.infos.sort_values("scene_id").index
        predictions_sorted = predictions[sorted_indices]
        logger.info("Predictions sorted by scene_id")
    else:
        predictions_sorted = predictions
        logger.warning("scene_id column not found, predictions not sorted")
    
    # Convert poses to numpy if they're tensors
    if isinstance(predictions_sorted.poses, torch.Tensor):
        poses_np = predictions_sorted.poses.cpu().numpy()
    else:
        poses_np = predictions_sorted.poses
    
    # Write to log file
    logger.info(f"Writing predictions to: {output_log_path}")
    
    with open(output_log_path, "w") as f:
        f.write("=" * 80 + "\n")
        f.write(f"MegaPose Predictions Log\n")
        f.write(f"Results file: {results_path}\n")
        f.write(f"Method: {method}\n")
        f.write(f"Total predictions: {len(predictions_sorted)}\n")
        f.write("=" * 80 + "\n\n")
        
        
        # Write each prediction
        for n in range(len(predictions_sorted)):
            f.write("-" * 80 + "\n")
            f.write(f"Prediction {n + 1} / {len(predictions_sorted)}\n")
            f.write("-" * 80 + "\n")
            
            # Write scene_id and view_id if available
            if "scene_id" in predictions_sorted.infos.columns:
                scene_id = predictions_sorted.infos.iloc[n]["scene_id"]
                f.write(f"Scene ID: {scene_id}\n")
            if "view_id" in predictions_sorted.infos.columns:
                view_id = predictions_sorted.infos.iloc[n]["view_id"]
                f.write(f"View ID: {view_id}\n")
            if "label" in predictions_sorted.infos.columns:
                label = predictions_sorted.infos.iloc[n]["label"]
                f.write(f"Label: {label}\n")
            f.write("\n")

            # Write pose matrix
            T = poses_np[n]
            
            # Extract translation and rotation for easier reading
            t = T[:3, 3]
            R = T[:3, :3]
            
            # Extract Euler angles (simple approximation)
            # Note: This is a simplified conversion, proper conversion would use scipy.spatial.transform
            f.write(f"\nTranslation (x, y, z): [{t[0]:.6f}, {t[1]:.6f}, {t[2]:.6f}]\n")
            f.write(f"Rotation matrix (3x3):\n")
            for i in range(3):
                f.write(f"  [{R[i,0]:8.4f} {R[i,1]:8.4f} {R[i,2]:8.4f}]\n")
            
            f.write("\n")
    
    logger.info(f"Successfully wrote {len(predictions_sorted)} predictions to {output_log_path}")


def main():
    set_logging_level("info")

    results_path = RESULTS_DIR / "h2a_tele_1" / "results.pth.tar"
    output_log = results_path.parent / "predictions.log"
    method = "final"

    log_predictions(results_path, output_log, method)


if __name__ == "__main__":
    main()

