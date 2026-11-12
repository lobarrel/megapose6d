"""
Script to compute pose evaluation scores from prediction results.

The pose score for one image is calculated as:
- Position score: |r_gt - r_est| / |r_gt|
- Orientation score: 2 * arccos(|⟨q_est, q_gt⟩|)
- Pose score: orientation_score + position_score
- Total score: average of pose scores over all images
"""

import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
import pandas as pd
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde
from scipy.signal import argrelextrema

# MegaPose imports
import megapose.utils.tensor_collection as tc
from megapose.datasets import datasets_cfg
from megapose.datasets.scene_dataset import SceneObservation
from megapose.evaluation.meters.utils import one_to_one_matching, angular_distance
from megapose.lib3d.transform import Transform


RESULTS_PATH = Path("local_data/results/multi_spacecraft_eval/webdataset.multi_spacecraft_test/gt+SO3_grid/results.pth.tar")
DATASET_NAME = "webdataset.multi_spacecraft_test"
OUTPUT_DIR = RESULTS_PATH.parent / "pose_scores"
EXCLUDE_CLUSTER_POLAR = True
REMOVE_OUTLIERS = True
MAX_POSE_SCORE_THRESHOLD = 5.0  # Remove points with pose_score above this threshold


def build_gt_data(
    ds_name: str,
    pred_infos: pd.DataFrame,
) -> tc.PandasTensorCollection:
    """Build GT only for frames that appear in predictions.

    We restrict the scene dataset frame_index to (scene_id, view_id) pairs
    present in pred_infos, so we do not iterate over unused frames.
    """
    scene_ds = datasets_cfg.make_scene_dataset(ds_name, load_depth=False)

    assert scene_ds.frame_index is not None, "Scene dataset must have a frame_index."
    frame_index = scene_ds.frame_index.copy()

    # Work in string space to be robust to int/str differences
    frame_index["scene_id"] = frame_index["scene_id"].astype(str)
    frame_index["view_id"] = frame_index["view_id"].astype(str)

    pred_pairs = (
        pred_infos[["scene_id", "view_id"]]
        .astype(str)
        .drop_duplicates()
        .reset_index(drop=True)
    )

    frame_index_filtered = frame_index.merge(
        pred_pairs, on=["scene_id", "view_id"], how="inner"
    )

    if len(frame_index_filtered) == 0:
        raise RuntimeError(
            "No overlap between prediction (scene_id, view_id) and scene dataset "
            "frame_index. Check that you are using the correct dataset name."
        )

    scene_ds.frame_index = frame_index_filtered.reset_index(drop=True)

    dataloader = DataLoader(
        scene_ds,
        batch_size=1,
        collate_fn=SceneObservation.collate_fn,
        shuffle=False,
        num_workers=0,
    )

    gt_list = []
    for batch in dataloader:
        gt_list.append(batch["gt_data"])
    gt_all = tc.concatenate(gt_list)
    return gt_all


def load_predictions(predictions_path: Path, prediction_key: str):
    """Load predictions (PandasTensorCollection) from results.pth.tar."""
    print(f"Loading predictions from: {predictions_path}")
    data = torch.load(predictions_path, map_location="cpu")

    # results.pth.tar contains a dict with key 'predictions'
    if isinstance(data, dict) and "predictions" in data:
        preds_all = data["predictions"]
    else:
        raise ValueError(
            f"Could not find 'predictions' dict in {predictions_path}. "
            f"Available keys: {list(data.keys()) if isinstance(data, dict) else 'not a dict'}"
        )

    if prediction_key not in preds_all:
        raise ValueError(
            f"Prediction key '{prediction_key}' not found. "
            f"Available keys: {list(preds_all.keys())}"
        )

    pred_data = preds_all[prediction_key]
    return pred_data


def match_predictions_to_gt(
    pred_data: tc.PandasTensorCollection, gt_data: tc.PandasTensorCollection
) -> Dict[str, Any]:
    """Create 1-1 matching between predictions and GT on (scene_id, view_id, label).

    Assumes there is at most one GT instance per (scene_id, view_id, label). If there are
    multiple instances with the same label in the same image, this will be ambiguous.
    """
    pred_infos = pred_data.infos.copy()
    gt_infos = gt_data.infos.copy()

    # Ensure consistent types for matching keys
    for col in ("scene_id", "view_id", "label"):
        if col in pred_infos.columns:
            pred_infos[col] = pred_infos[col].astype(str)
        if col in gt_infos.columns:
            gt_infos[col] = gt_infos[col].astype(str)

    matches = one_to_one_matching(
        pred_infos, gt_infos, keys=("scene_id", "view_id", "label"), allow_pred_missing=True
    )

    if len(matches) == 0:
        raise RuntimeError("No matches found between predictions and ground truth.")

    print(f"Matched {len(matches)} prediction entries to GT.")

    pred_matched = pred_data[matches.pred_id]
    gt_matched = gt_data[matches.gt_id]
    return {
        "matches": matches,
        "pred": pred_matched,
        "gt": gt_matched,
    }


def detect_outliers(
    pose_scores: np.ndarray,
    max_threshold: float,
) -> np.ndarray:
    """Detect outliers in pose scores by thresholding.
    
    Args:
        pose_scores: Array of pose scores
        max_threshold: Maximum allowed pose_score (points above this are outliers)
    
    Returns:
        Boolean array where True indicates an outlier (pose_score > max_threshold)
    """
    outliers = pose_scores > max_threshold
    return outliers


def compute_pose_scores(
    pred_data: tc.PandasTensorCollection,
    gt_data: tc.PandasTensorCollection,
) -> Dict[str, Any]:
    """Compute pose evaluation scores as specified.
    
    Both pred_data and gt_data should have poses in TCO format (object to camera).
    
    Returns:
        Dictionary with:
        - 'position_scores': array of position scores per image
        - 'orientation_scores': array of orientation scores per image
        - 'pose_scores': array of pose scores per image
        - 'total_score': average pose score over all images
        - 'summary': dict with summary statistics
        - 'df': DataFrame with per-image scores
    """
    # Extract poses and ensure float32 dtype
    TCO_gt = gt_data.poses.float()  # [N,4,4] - TCO (object to camera)
    TCO_pred = pred_data.poses.float()  # [N,4,4] - TCO (object to camera)
    N = TCO_gt.shape[0]
    
    if N == 0:
        raise RuntimeError("No matched prediction/GT pairs to evaluate.")

    print(f"Computing pose scores for {N} matched pairs...")

    # Extract translation vectors (positions)
    r_gt = TCO_gt[:, :3, 3]  # [N, 3] - ground truth position vectors
    r_est = TCO_pred[:, :3, 3]  # [N, 3] - estimated position vectors

    # Position score: |r_gt - r_est| / |r_gt|
    position_error = torch.norm(r_gt - r_est, dim=-1)  # [N] - 2-norm of position error
    r_gt_norm = torch.norm(r_gt, dim=-1)  # [N] - norm of ground truth position
    position_scores = position_error / r_gt_norm  # [N]
    
    # Handle potential division by zero (shouldn't happen, but safe)
    position_scores = torch.where(
        r_gt_norm > 1e-8,
        position_scores,
        torch.zeros_like(position_scores)
    )

    # Extract quaternions for orientation score
    # Convert transforms to quaternions
    quats_gt_list = []
    quats_pred_list = []
    for n in range(N):
        quat_gt = Transform(TCO_gt[n].cpu().numpy()).quaternion.coeffs()  # xyzw format
        quat_pred = Transform(TCO_pred[n].cpu().numpy()).quaternion.coeffs()  # xyzw format
        quats_gt_list.append(quat_gt)
        quats_pred_list.append(quat_pred)
    
    quats_gt = torch.from_numpy(np.stack(quats_gt_list)).float()  # [N, 4]
    quats_pred = torch.from_numpy(np.stack(quats_pred_list)).float()  # [N, 4]

    # Orientation score: 2 * arccos(|⟨q_est, q_gt⟩|)
    orientation_scores = angular_distance(quats_pred, quats_gt)  # [N] in radians

    # Pose score: orientation_score + position_score (1-norm)
    pose_scores = orientation_scores + position_scores  # [N]

    # Total score: average of pose scores over all images
    total_score = pose_scores.mean().item()

    # Convert to numpy for easier handling
    position_scores_np = position_scores.cpu().numpy()
    orientation_scores_np = orientation_scores.cpu().numpy()
    pose_scores_np = pose_scores.cpu().numpy()

    # Create summary statistics
    summary = {
        "total_score": float(total_score),
        "mean_position_score": float(position_scores.mean().item()),
        "mean_orientation_score": float(orientation_scores.mean().item()),
        "mean_pose_score": float(pose_scores.mean().item()),
        "std_position_score": float(position_scores.std().item()),
        "std_orientation_score": float(orientation_scores.std().item()),
        "std_pose_score": float(pose_scores.std().item()),
        "min_pose_score": float(pose_scores.min().item()),
        "max_pose_score": float(pose_scores.max().item()),
        "median_pose_score": float(pose_scores.median().item()),
        "num_images": int(N),
    }

    # Create per-image DataFrame
    labels_arr = np.asarray(pred_data.infos["label"].astype(str).values)
    df = pd.DataFrame(
        {
            "scene_id": pred_data.infos["scene_id"].values,
            "view_id": pred_data.infos["view_id"].values,
            "label": labels_arr,
            "position_score": position_scores_np,
            "orientation_score": orientation_scores_np,
            "pose_score": pose_scores_np,
        }
    )

    return {
        "position_scores": position_scores_np,
        "orientation_scores": orientation_scores_np,
        "pose_scores": pose_scores_np,
        "total_score": total_score,
        "summary": summary,
        "df": df,
    }


def plot_score_distributions(df: pd.DataFrame, output_dir: Path):
    """Plot distributions of position, orientation, and pose scores.
    
    Args:
        df: DataFrame with columns: position_score, orientation_score, pose_score
        output_dir: Directory to save plots
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # ------------------ Density plot ------------------

    # Set style
    sns.set_style("whitegrid")
    
    fig, ax = plt.subplots(figsize=(12, 7))

    # Position score distribution - KDE density plot
    sns.kdeplot(data=df['position_score'], ax=ax, fill=True, color='skyblue', 
                alpha=0.5, linewidth=2.5, label='Position Score')
    ax.axvline(df['position_score'].mean(), color='darkblue', linestyle='--', 
               linewidth=2, alpha=0.7, label=f'Position Mean: {df["position_score"].mean():.4f}')
    
    # Orientation score distribution - KDE density plot
    sns.kdeplot(data=df['orientation_score'], ax=ax, fill=True, color='lightcoral', 
                alpha=0.5, linewidth=2.5, label='Orientation Score')
    ax.axvline(df['orientation_score'].mean(), color='darkred', linestyle='--', 
               linewidth=2, alpha=0.7, label=f'Orientation Mean: {df["orientation_score"].mean():.4f}')
    
    # Pose score distribution - KDE density plot
    sns.kdeplot(data=df['pose_score'], ax=ax, fill=True, color='lightgreen', 
                alpha=0.5, linewidth=2.5, label='Pose Score')
    ax.axvline(df['pose_score'].mean(), color='darkgreen', linestyle='--', 
               linewidth=2, alpha=0.7, label=f'Pose Mean: {df["pose_score"].mean():.4f}')
    
    ax.set_xlabel('Score Value', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Score Distributions', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, framealpha=0.9, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = output_dir / "01_score_distributions.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # ----------------- Scatter plot: Position score vs Orientation score -----------------

    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create scatter plot with color-coding by pose score
    scatter = ax.scatter(df['position_score'], df['orientation_score'], 
                        c=df['pose_score'], cmap='viridis', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Pose Score', fontsize=12)
    
    # Add mean lines
    ax.axvline(df['position_score'].mean(), color='red', linestyle='--', alpha=0.7, linewidth=2,
               label=f'Mean Position: {df["position_score"].mean():.4f}')
    ax.axhline(df['orientation_score'].mean(), color='orange', linestyle='--', alpha=0.7, linewidth=2,
               label=f'Mean Orientation: {df["orientation_score"].mean():.4f}')
    
    ax.set_xlabel('Position Score', fontsize=12)
    ax.set_ylabel('Orientation Score', fontsize=12)
    ax.set_title('Position Score vs Orientation Score', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = output_dir / "02_position_vs_orientation.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    


def plot_per_object_scores(df: pd.DataFrame, output_dir: Path):
    """Plot scores grouped by object label to identify objects with worse performance.
    
    Args:
        df: DataFrame with columns: label, position_score, orientation_score, pose_score
        output_dir: Directory to save plots
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set style
    sns.set_style("whitegrid")
    
    # Count samples per object and sort by mean pose score (best to worst: ascending order)
    object_stats = df.groupby('label').agg({
        'pose_score': ['mean', 'std', 'count'],
        'position_score': 'mean',
        'orientation_score': 'mean',
    }).round(4)
    object_stats.columns = ['mean_pose_score', 'std_pose_score', 'count', 
                            'mean_position_score', 'mean_orientation_score']
    print("\nPer-object performance statistics:")
    print(object_stats.sort_values('mean_pose_score', ascending=True).to_string())
    # Sort by ascending (best/lowest first) for the bar plot
    object_stats_sorted = object_stats.sort_values('mean_pose_score', ascending=True)
    
    # For box plot: sort worst to best (descending) so worst is at top
    object_stats_desc = object_stats.sort_values('mean_pose_score', ascending=False)
    
    # ----------------- Box plot of pose scores per object -----------------
    
    fig, ax = plt.subplots(figsize=(max(12, len(object_stats_desc) * 0.8), 8))
    
    # Get labels sorted by mean pose score (worst first - descending)
    labels_sorted_worst_first = object_stats_desc.index.tolist()
    
    box_data = [df[df['label'] == label]['pose_score'].values for label in labels_sorted_worst_first]
    
    bp = ax.boxplot(box_data, labels=labels_sorted_worst_first, vert=True, patch_artist=True)
    
    # Color boxes based on performance: red = highest/worst, green = lowest/best
    n_objects = len(labels_sorted_worst_first)
    colors = plt.cm.RdYlGn(np.linspace(0.0, 1.0, n_objects))
    for i, patch in enumerate(bp['boxes']):
        patch.set_facecolor(colors[i])
        patch.set_alpha(0.7)
    
    ax.set_xlabel('Object Label', fontsize=12)
    ax.set_ylabel('Pose Score', fontsize=12)
    ax.set_title('Pose Score Distribution per Object', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    output_path = output_dir / "03_boxplot_pose_scores_per_object.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # ----------------- Bar plot of mean scores per object -----------------
    
    # Sorted from best (lowest) to worst (highest)
    labels_sorted_best_first = object_stats_sorted.index.tolist()
    
    fig, ax = plt.subplots(figsize=(max(12, len(object_stats_sorted) * 0.8), 8))
    
    x_pos = np.arange(len(labels_sorted_best_first))
    width = 0.25  # Width of bars
    
    # Prepare data
    pose_means = [object_stats_sorted.loc[label, 'mean_pose_score'] for label in labels_sorted_best_first]
    pos_means = [object_stats_sorted.loc[label, 'mean_position_score'] for label in labels_sorted_best_first]
    orient_means = [object_stats_sorted.loc[label, 'mean_orientation_score'] for label in labels_sorted_best_first]
    
    # Create bars
    bars1 = ax.barh(x_pos - width, pos_means, width, label='Position Score', 
                    color='skyblue', edgecolor='black', alpha=0.8)
    bars2 = ax.barh(x_pos, orient_means, width, label='Orientation Score', 
                    color='lightcoral', edgecolor='black', alpha=0.8)
    bars3 = ax.barh(x_pos + width, pose_means, width, label='Pose Score', 
                    color='lightgreen', edgecolor='black', alpha=0.8)
    
    # Set labels and title
    ax.set_yticks(x_pos)
    ax.set_yticklabels(labels_sorted_best_first)
    ax.set_xlabel('Mean Score', fontsize=12)
    ax.set_ylabel('Target Label', fontsize=12)
    ax.set_title('Mean Scores per Target', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add count labels on the right side
    for i, (label, row) in enumerate(object_stats_sorted.iterrows()):
        max_score = max(pose_means[i], pos_means[i], orient_means[i])
        ax.text(max_score * 1.05, i, f"n={int(row['count'])}", 
                va='center', fontsize=8, style='italic')
    
    plt.tight_layout()
    output_path = output_dir / "04_mean_scores_per_object.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def analyze_orientation_concentration(
    orientation_scores_rad: np.ndarray,
    interval_half_width_deg: float = 5.0,
    kde_n_points: int = 1000,
    output_dir: Optional[Path] = None,
    labels: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Analyse where orientation-score samples concentrate.

    The function converts orientation scores from radians to degrees,
    estimates the probability density via Gaussian KDE, locates the
    dominant peak(s) (local maxima), defines an interval of
    ``[peak - half_width, peak + half_width]`` around each peak, and
    reports the percentage of samples that fall inside each interval.

    Args:
        orientation_scores_rad: 1-D array of orientation scores in **radians**.
        interval_half_width_deg: Half-width (in degrees) of the interval
            centred on each detected peak.  Default 5.0 degrees.
        kde_n_points: Number of evenly-spaced evaluation points for the KDE.
        output_dir: If given, a diagnostic plot is saved here.
        labels: Optional per-sample object labels (same length as
            ``orientation_scores_rad``).  When supplied the analysis is
            repeated per-object on a separate subplot.

    Returns:
        Dictionary with:
        - ``'orientation_scores_deg'``: scores converted to degrees.
        - ``'peaks'``: list of dicts, one per detected peak, each with
          ``'peak_deg'``, ``'interval'`` (lo, hi) in degrees, and
          ``'pct_in_interval'`` (percentage of samples inside).
        - ``'global_summary'``: string suitable for printing.
        - ``'per_object'`` (only when *labels* is not None): dict mapping
          each label to its own list-of-peak dicts.
    """
    # --- Convert to degrees ---------------------------------------------------
    orientation_deg = np.rad2deg(orientation_scores_rad)

    # --- Fit KDE and locate peaks --------------------------------------------
    peaks_info = _find_peaks_kde(
        orientation_deg,
        half_width=interval_half_width_deg,
        n_points=kde_n_points,
    )

    # --- Build summary string -------------------------------------------------
    lines: List[str] = []
    lines.append("Orientation-score concentration analysis")
    lines.append("=" * 55)
    lines.append(f"  Total samples : {len(orientation_deg)}")
    lines.append(f"  Mean           : {orientation_deg.mean():.2f} deg")
    lines.append(f"  Median         : {np.median(orientation_deg):.2f} deg")
    lines.append(f"  Std            : {orientation_deg.std():.2f} deg")
    lines.append(f"  Min / Max      : {orientation_deg.min():.2f} / {orientation_deg.max():.2f} deg")
    lines.append("")
    for i, pk in enumerate(peaks_info):
        lines.append(f"  Peak {i + 1}: {pk['peak_deg']:.2f} deg")
        lines.append(
            f"    Interval  : [{pk['interval'][0]:.2f}, {pk['interval'][1]:.2f}] deg"
        )
        lines.append(
            f"    Samples in interval : {pk['count_in_interval']} / {len(orientation_deg)}"
            f"  ({pk['pct_in_interval']:.1f}%)"
        )
    global_summary = "\n".join(lines)

    # --- Per-object breakdown (optional) -------------------------------------
    per_object: Optional[Dict[str, List[Dict[str, Any]]]] = None
    if labels is not None:
        per_object = {}
        unique_labels = np.unique(labels)
        for lbl in unique_labels:
            mask = labels == lbl
            obj_deg = orientation_deg[mask]
            per_object[str(lbl)] = _find_peaks_kde(
                obj_deg,
                half_width=interval_half_width_deg,
                n_points=kde_n_points,
            )

    # --- Diagnostic plot (optional) ------------------------------------------
    if output_dir is not None:
        _plot_orientation_concentration(
            orientation_deg,
            peaks_info,
            interval_half_width_deg,
            output_dir,
            labels=labels,
            per_object=per_object,
        )

    return {
        "orientation_scores_deg": orientation_deg,
        "peaks": peaks_info,
        "global_summary": global_summary,
        "per_object": per_object,
    }


# ---------------------------------------------------------------------------
#  Internal helpers
# ---------------------------------------------------------------------------

def _find_peaks_kde(
    values: np.ndarray,
    half_width: float,
    n_points: int = 1000,
    min_prominence: float = 0.05,
) -> List[Dict[str, Any]]:
    """Locate peaks of a KDE fit and compute interval statistics.

    Args:
        values: 1-D array of sample values (in degrees).
        half_width: Half-width of the interval around each peak.
        n_points: Number of evaluation points for the KDE.
        min_prominence: Peaks whose density is below
            ``min_prominence * max_density`` are discarded.

    Returns:
        List of dicts sorted by density (strongest peak first), each
        containing ``peak_deg``, ``interval``, ``count_in_interval``,
        and ``pct_in_interval``.
    """
    if len(values) < 2:
        return []

    # Fit KDE
    kde = gaussian_kde(values, bw_method="scott")
    x_grid = np.linspace(values.min() - 1.0, values.max() + 1.0, n_points)
    density = kde(x_grid)

    # Find local maxima
    # order=max(1,...) ensures we look at least 1 neighbour on each side
    order = max(1, n_points // 50)
    local_max_idx = argrelextrema(density, np.greater, order=order)[0]

    # Always consider the global maximum (may be at the boundary)
    global_max_idx = int(np.argmax(density))
    if global_max_idx not in local_max_idx:
        local_max_idx = np.append(local_max_idx, global_max_idx)

    # Filter by prominence
    max_density = density.max()
    local_max_idx = local_max_idx[density[local_max_idx] >= min_prominence * max_density]

    # Sort peaks by density (strongest first)
    local_max_idx = local_max_idx[np.argsort(-density[local_max_idx])]

    # Build result list
    results: List[Dict[str, Any]] = []
    for idx in local_max_idx:
        peak_val = float(x_grid[idx])
        lo = peak_val - half_width
        hi = peak_val + half_width
        in_interval = np.sum((values >= lo) & (values <= hi))
        pct = 100.0 * in_interval / len(values)
        results.append(
            {
                "peak_deg": peak_val,
                "peak_density": float(density[idx]),
                "interval": (lo, hi),
                "count_in_interval": int(in_interval),
                "pct_in_interval": float(pct),
            }
        )

    return results


def _plot_orientation_concentration(
    orientation_deg: np.ndarray,
    peaks_info: List[Dict[str, Any]],
    half_width: float,
    output_dir: Path,
    labels: Optional[np.ndarray] = None,
    per_object: Optional[Dict[str, List[Dict[str, Any]]]] = None,
):
    """Save a diagnostic plot showing the KDE, detected peaks, and intervals."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_style("whitegrid")

    # --- Global plot ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(13, 7))

    # KDE curve
    kde = gaussian_kde(orientation_deg, bw_method="scott")
    x_grid = np.linspace(
        max(0, orientation_deg.min() - 2), orientation_deg.max() + 2, 500
    )
    density = kde(x_grid)
    ax.plot(x_grid, density, color="steelblue", linewidth=2.5, label="KDE")
    ax.fill_between(x_grid, density, alpha=0.20, color="steelblue")

    # Histogram (light, behind KDE)
    ax.hist(
        orientation_deg,
        bins="auto",
        density=True,
        color="lightgrey",
        edgecolor="white",
        alpha=0.50,
        label="Histogram",
    )

    # Shade intervals and mark peaks
    palette = plt.cm.Set1.colors  # type: ignore[attr-defined]
    for i, pk in enumerate(peaks_info):
        colour = palette[i % len(palette)]
        lo, hi = pk["interval"]
        ax.axvspan(lo, hi, alpha=0.18, color=colour)
        ax.axvline(
            pk["peak_deg"],
            color=colour,
            linestyle="--",
            linewidth=2,
            label=(
                f"Peak {i + 1}: {pk['peak_deg']:.1f} deg  "
                f"[{lo:.1f}, {hi:.1f}] "
                f"({pk['pct_in_interval']:.1f}%)"
            ),
        )

    ax.set_xlabel("Orientation Score (degrees)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(
        "Orientation Score Concentration Analysis", fontsize=14, fontweight="bold"
    )
    ax.legend(fontsize=9, framealpha=0.9, loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(
        output_dir / "05_orientation_score_concentration.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # --- Per-object subplot grid (if labels provided) -------------------------
    if labels is not None and per_object is not None:
        unique_labels = sorted(per_object.keys())
        n_objs = len(unique_labels)
        ncols = min(3, n_objs)
        nrows = int(np.ceil(n_objs / ncols))
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(6 * ncols, 5 * nrows), squeeze=False
        )

        for idx, lbl in enumerate(unique_labels):
            row, col = divmod(idx, ncols)
            ax = axes[row][col]
            obj_deg = orientation_deg[labels == lbl]
            if len(obj_deg) < 2:
                ax.set_title(f"{lbl} (n={len(obj_deg)})")
                continue
            obj_kde = gaussian_kde(obj_deg, bw_method="scott")
            xg = np.linspace(
                max(0, obj_deg.min() - 2), obj_deg.max() + 2, 300
            )
            ax.plot(xg, obj_kde(xg), color="steelblue", linewidth=2)
            ax.fill_between(xg, obj_kde(xg), alpha=0.2, color="steelblue")
            ax.hist(
                obj_deg,
                bins="auto",
                density=True,
                color="lightgrey",
                edgecolor="white",
                alpha=0.4,
            )
            for j, pk in enumerate(per_object[lbl]):
                colour = palette[j % len(palette)]
                lo, hi = pk["interval"]
                ax.axvspan(lo, hi, alpha=0.15, color=colour)
                ax.axvline(pk["peak_deg"], color=colour, linestyle="--", linewidth=1.5)
            title = f"{lbl} (n={len(obj_deg)})"
            obj_peaks = per_object[lbl]
            if obj_peaks:
                pk0 = obj_peaks[0]
                title += f"\nP1={pk0['peak_deg']:.1f}°  {pk0['pct_in_interval']:.1f}%"
            if len(obj_peaks) >= 2:
                pk1 = obj_peaks[1]
                title += f"  |  P2={pk1['peak_deg']:.1f}°  {pk1['pct_in_interval']:.1f}%"
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Orientation (deg)", fontsize=9)
            ax.set_ylabel("Density", fontsize=9)
            ax.grid(True, alpha=0.3)

        # Hide unused subplots
        for idx in range(n_objs, nrows * ncols):
            row, col = divmod(idx, ncols)
            axes[row][col].set_visible(False)

        plt.suptitle(
            "Per-Object Orientation Concentration", fontsize=14, fontweight="bold", y=1.01
        )
        plt.tight_layout()
        fig.savefig(
            output_dir / "06_orientation_concentration_per_object.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)


def main():

    # 1) Load predictions
    pred_data = load_predictions(RESULTS_PATH, "final")

    # 2) Build GT data from scene dataset (only for frames in predictions)
    print(f"Building GT data from scene dataset: {DATASET_NAME}")
    gt_data = build_gt_data(DATASET_NAME, pred_data.infos)

    # 3) Match predictions to GT
    matched = match_predictions_to_gt(pred_data, gt_data)
    pred_matched = matched["pred"]
    gt_matched = matched["gt"]

    if EXCLUDE_CLUSTER_POLAR:
        # Filter out samples with label "cluster_ii_fm5" and "polar"
        print(f"Filtering out samples with label 'cluster_ii_fm5' and 'polar'...")
        print(f"  Samples before filtering: {len(pred_matched)}")
        
        # Create mask to exclude cluster_ii_fm5 and polar
        include_mask = ~(pred_matched.infos["label"].astype(str).isin(["cluster_ii_fm5", "polar"]))
        n_excluded = (~include_mask).sum()
        
        if n_excluded > 0:
            print(f"  Excluding {n_excluded} samples with label 'cluster_ii_fm5' and 'polar'")
            # Convert boolean mask to integer indices
            include_indices = np.where(include_mask)[0]
            # Filter both pred and gt using the indices
            pred_matched = pred_matched[include_indices]
            gt_matched = gt_matched[include_indices]
        
        print(f"  Samples after filtering: {len(pred_matched)}")

    # 4) Compute initial pose scores to detect outliers
    print("Computing initial pose scores for outlier detection...")
    initial_results = compute_pose_scores(pred_matched, gt_matched)
    
    # 5) Detect and remove outliers if enabled
    if REMOVE_OUTLIERS:
        print(f"\nDetecting outliers (removing points with pose_score > {MAX_POSE_SCORE_THRESHOLD})...")
        outlier_mask = detect_outliers(
            initial_results['pose_scores'],
            max_threshold=MAX_POSE_SCORE_THRESHOLD
        )
        n_outliers = outlier_mask.sum()
        n_total = len(outlier_mask)
        
        if n_outliers > 0:
            print(f"  Found {n_outliers} outliers out of {n_total} samples ({100*n_outliers/n_total:.2f}%)")
            
            # Get indices of non-outliers
            keep_indices = np.where(~outlier_mask)[0]
            
            # Filter both pred and gt using the indices
            pred_matched = pred_matched[keep_indices]
            gt_matched = gt_matched[keep_indices]
            
            print(f"  Removed {n_outliers} outliers, {len(keep_indices)} samples remaining")
        else:
            print(f"  No outliers detected")
    
    # 6) Compute final pose scores (on filtered data if outliers were removed)
    print("\nComputing final pose scores...")
    results = compute_pose_scores(pred_matched, gt_matched)

    # 7) Print results
    print("\n" + "=" * 60)
    print("POSE EVALUATION SCORES")
    if REMOVE_OUTLIERS:
        print("(Outliers removed)")
    print("=" * 60)
    print(f"\nTotal Score (average pose score): {results['total_score']:.6f}")
    print(f"\nPer-image Statistics:")
    print(f"  Mean position score:    {results['summary']['mean_position_score']:.6f}")
    print(f"  Mean orientation score: {results['summary']['mean_orientation_score']:.6f}")
    print(f"  Mean pose score:        {results['summary']['mean_pose_score']:.6f}")
    print(f"  Min pose score:         {results['summary']['min_pose_score']:.6f}")
    print(f"  Max pose score:         {results['summary']['max_pose_score']:.6f}")
    
    # Show sample per-image scores
    print(f"\nSample per-image scores:")
    print(results['df'].head(10).to_string(index=False))

    # 8) Generate plots
    print("\n" + "=" * 60)
    print("GENERATING PLOTS")
    if REMOVE_OUTLIERS:
        print("(Outliers excluded from plots)")
    print("=" * 60)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Plot score distributions
    plot_score_distributions(results['df'], OUTPUT_DIR)
    
    # Plot per-object scores
    plot_per_object_scores(results['df'], OUTPUT_DIR)
    
    # 8b) Orientation-score concentration analysis
    print("\n" + "=" * 60)
    print("ORIENTATION SCORE CONCENTRATION ANALYSIS")
    print("=" * 60)
    conc = analyze_orientation_concentration(
        orientation_scores_rad=results['orientation_scores'],
        interval_half_width_deg=5.0,
        output_dir=OUTPUT_DIR,
        labels=np.asarray(results['df']['label'].values),
    )
    print(conc['global_summary'])
    if conc['per_object'] is not None:
        print("\n  Per-object peak breakdown:")
        print(f"  {'Object':>20s}   {'Peak 1 (deg)':>14s}  {'% in P1':>8s}   {'Peak 2 (deg)':>14s}  {'% in P2':>8s}")
        print(f"  {'-'*20}   {'-'*14}  {'-'*8}   {'-'*14}  {'-'*8}")
        for lbl, pks in sorted(conc['per_object'].items()):
            pk1_str = pk1_pct = pk2_str = pk2_pct = "—"
            if len(pks) >= 1:
                pk0 = pks[0]
                pk1_str = f"{pk0['peak_deg']:.1f}"
                pk1_pct = f"{pk0['pct_in_interval']:.1f}%"
            if len(pks) >= 2:
                pk1_obj = pks[1]
                pk2_str = f"{pk1_obj['peak_deg']:.1f}"
                pk2_pct = f"{pk1_obj['pct_in_interval']:.1f}%"
            print(
                f"  {lbl:>20s}   {pk1_str:>14s}  {pk1_pct:>8s}   {pk2_str:>14s}  {pk2_pct:>8s}"
            )

    # 9) Save results to disk
    print("\n" + "=" * 60)
    print("SAVING RESULTS")
    print("=" * 60)

    
    # Save per-image DataFrame
    results['df'].to_csv(OUTPUT_DIR / "pose_scores.csv", index=False)
    
    print(f"\nSaved all results to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

