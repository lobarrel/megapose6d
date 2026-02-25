#!/usr/bin/env python3
"""
Script to visualize camera trajectory from pose predictions.

Given pose predictions in camera coordinates (TCO - object pose in camera frame),
this script inverts them to get camera poses (TOC - camera pose in object frame)
and visualizes the camera trajectory.
"""

import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
from typing import Optional

# Import MegaPose utilities
# Try to import from installed package first, then fall back to local src
try:
    from megapose.lib3d.transform_ops import invert_transform_matrices
    from megapose.utils.tensor_collection import PandasTensorCollection
except ImportError:
    import sys
    src_path = Path(__file__).parent.parent.parent
    if src_path.exists():
        sys.path.insert(0, str(src_path))
        from megapose.lib3d.transform_ops import invert_transform_matrices
        from megapose.utils.tensor_collection import PandasTensorCollection
    else:
        raise ImportError(
            "Could not import megapose. Please ensure megapose is installed "
            "or the src directory exists."
        )


def load_predictions(results_path: Path, method: str = "final"):
    """Load predictions from results file.
    
    Args:
        results_path: Path to results.pth.tar file
        method: Method name in predictions dict (default: "final")
    
    Returns:
        Predictions object (PandasTensorCollection) with poses and infos
    """
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")
    
    print(f"Loading predictions from: {results_path}")
    results = torch.load(results_path, map_location="cpu")
    
    if "predictions" not in results:
        raise ValueError("Results file does not contain 'predictions' key")
    
    if method not in results["predictions"]:
        available_methods = list(results["predictions"].keys())
        raise ValueError(
            f"Method '{method}' not found in predictions. "
            f"Available methods: {available_methods}"
        )
    
    predictions = results["predictions"][method]
    print(f"Loaded {len(predictions)} predictions using method '{method}'")
    
    return predictions


def fix_object_yz_rotation(poses_tco: torch.Tensor):
    """
    Remove rotation around the object z-axis in each TCO pose.
    Keeps the same object z-axis but rebuilds x,y orthogonal to z.

    Args:
        poses_tco: (N,4,4) object poses in camera coordinates

    Returns:
        corrected_poses_tco: (N,4,4) tensor
    """
    if isinstance(poses_tco, np.ndarray):
        poses_tco = torch.from_numpy(poses_tco)

    poses_tco = poses_tco.clone()
    R = poses_tco[:, :3, :3].cpu().numpy()

    N = R.shape[0]
    R_corr = np.zeros_like(R)

    ref_vector = np.array([1.0, 0.0, 0.0])

    for i in range(N):
        x = R[i][:, 0]
        x = x / np.linalg.norm(x)

        # Avoid degeneracy
        if abs(np.dot(x, ref_vector)) > 0.99:
            print(f"Degeneracy detected for frame {i}")
            ref_vector = np.array([0.0, 1.0, 0.0])

        z = np.cross(x, ref_vector)
        z /= np.linalg.norm(z)

        y = np.cross(z, x)

        R_corr[i] = np.column_stack([x, y, z])
        #print(R_corr[i])

    poses_tco[:, :3, :3] = torch.from_numpy(R_corr).type_as(poses_tco)
    return poses_tco




def sort_predictions_by_scene(predictions):

    infos = predictions.infos
    scene_ids = infos["scene_id"].values
    view_ids = infos["view_id"].values
    
    # Create sort indices: sort by scene_id first, then view_id
    sort_indices = np.lexsort((view_ids, scene_ids))
    
    # Sort the predictions
    sorted_infos = infos.iloc[sort_indices].reset_index(drop=True)
    sorted_poses = predictions.poses[sort_indices]
    
    # Create new PandasTensorCollection with sorted data
    sorted_predictions = PandasTensorCollection(
        infos=sorted_infos,
        poses=sorted_poses
    )
    
    return sorted_predictions


def extract_camera_poses(predictions):

    # Sort predictions by scene_id and view_id first
    print("Sorting predictions by scene_id and view_id...")
    predictions = sort_predictions_by_scene(predictions)
    
    # Get poses (TCO: object in camera coordinates)
    poses_tco = predictions.poses  # Shape: (N, 4, 4)

    # Remove rotation around the object z-axis in each TCO pose.
    poses_tco_fixed = fix_object_yz_rotation(poses_tco)

    # Invert to get TOC (camera in object coordinates)
    poses_toc = invert_transform_matrices(poses_tco_fixed)

    # Extract camera positions
    camera_positions = poses_toc[:, :3, 3].cpu().numpy()  # (N, 3)
    
    # Extract camera rotations
    camera_rotations = poses_toc[:, :3, :3].cpu().numpy()  # (N, 3, 3)
    
    # Extract metadata
    infos = predictions.infos
    scene_ids = infos["scene_id"].values
    view_ids = infos["view_id"].values
    labels = infos["label"].values
    
    return {
        "camera_positions": camera_positions,
        "camera_rotations": camera_rotations,
        "scene_ids": scene_ids,
        "view_ids": view_ids,
        "labels": labels,
    }



def smooth_trajectory(positions, window_size=5):

    if len(positions) < 3:
        return positions
    
    n_points = len(positions)
    smoothed = positions.copy()
    
    # Simple moving average
    window = min(window_size, n_points)
    if window % 2 == 0:
        window += 1  # Make odd
    
    half_window = window // 2
    
    for i in range(n_points):
        start_idx = max(0, i - half_window)
        end_idx = min(n_points, i + half_window + 1)
        smoothed[i] = np.mean(positions[start_idx:end_idx], axis=0)
    
    return smoothed




def visualize_trajectory(
    camera_data,
    output_path: Optional[Path] = None,
    show_axes: bool = True,
    show_connections: bool = True,
    color_by: str = "time",
    smoothing: bool = False,
    smooth_window_size: int = 5,
):
    """Visualize camera trajectory in 3D.
    
    Args:
        camera_data: Dictionary with camera poses and metadata
        output_path: Path to save the visualization (optional)
        show_axes: Whether to show coordinate axes at each point
        show_connections: Whether to connect trajectory points with lines
        color_by: How to color the trajectory ("time", "scene", "label")
        smoothing: Whether to apply moving average smoothing to positions and rotations
        smooth_window_size: Window size for smoothing (default: 5)
    """
    positions = camera_data["camera_positions"]
    rotations = camera_data["camera_rotations"]
    scene_ids = camera_data["scene_ids"]
    view_ids = camera_data["view_ids"]
    labels = camera_data["labels"]
    
    # Apply smoothing if requested
    if smoothing:
        print(f"Applying moving average smoothing (window={smooth_window_size})...")
        raw_positions = positions.copy()
        positions = smooth_trajectory(positions, window_size=smooth_window_size)

        smoothing_errors = np.linalg.norm(positions - raw_positions, axis=1)
        print(f"\n=== Smoothing Error (raw vs smoothed) ===")
        print(f"  Mean:   {np.mean(smoothing_errors):.4f} m")
        print(f"  Median: {np.median(smoothing_errors):.4f} m")
        print(f"  Max:    {np.max(smoothing_errors):.4f} m")
        print(f"  Std:    {np.std(smoothing_errors):.4f} m")

    cam_to_obj_distances = np.linalg.norm(positions, axis=1)
    print(f"\nCamera-to-object distance{' (after smoothing)' if smoothing else ''}:")
    print(f"  Average: {np.mean(cam_to_obj_distances):.3f} m")
    print(f"  Min:     {np.min(cam_to_obj_distances):.3f} m")
    print(f"  Max:     {np.max(cam_to_obj_distances):.3f} m")
    print(f"  Std:     {np.std(cam_to_obj_distances):.3f} m")
    
    n_points = len(positions)
    
    # Create figure
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Determine colors
    if color_by == "time":
        colors = plt.cm.viridis(np.linspace(0, 1, n_points))
    elif color_by == "scene":
        unique_scenes = np.unique(scene_ids)
        n_scenes = len(unique_scenes)
        scene_color_map = {scene: plt.cm.tab20(i % 20) 
                          for i, scene in enumerate(unique_scenes)}
        colors = np.array([scene_color_map[scene] for scene in scene_ids])
    elif color_by == "label":
        unique_labels = np.unique(labels)
        n_labels = len(unique_labels)
        label_color_map = {label: plt.cm.tab20(i % 20) 
                          for i, label in enumerate(unique_labels)}
        colors = np.array([label_color_map[label] for label in labels])
    else:
        colors = ['blue'] * n_points
    
    # Plot trajectory points
    ax.scatter(
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],
        c=colors,
        s=50,
        alpha=0.7,
        label='Camera positions'
    )
    
    # Connect points with lines if requested
    if show_connections:
        ax.plot(
            positions[:, 0],
            positions[:, 1],
            positions[:, 2],
            'b-',
            alpha=0.3,
            linewidth=1,
            label='Trajectory'
        )
    
    # Draw object at origin (0, 0, 0) with coordinate axes
    object_pos = np.array([0.0, 0.0, 0.0])
    ax.scatter(
        [object_pos[0]],
        [object_pos[1]],
        [object_pos[2]],
        c='black',
        s=100,
        alpha=1.0,
        marker='o',
        label='Object (origin)'
    )
    
    # Draw object coordinate axes (standard X, Y, Z)
    if len(positions) > 0:
        axis_length = np.max(np.ptp(positions, axis=0)) * 0.1  # 10% of range for object axes
    else:
        axis_length = 1.0
    
    # X axis (red) - [1, 0, 0]
    x_end = object_pos + np.array([1.0, 0.0, 0.0]) * axis_length
    ax.plot([object_pos[0], x_end[0]], [object_pos[1], x_end[1]], [object_pos[2], x_end[2]], 
           'r-', linewidth=3, alpha=1.0, label='Object X-axis')
    
    # Y axis (green) - [0, 1, 0]
    y_end = object_pos + np.array([0.0, 1.0, 0.0]) * axis_length
    ax.plot([object_pos[0], y_end[0]], [object_pos[1], y_end[1]], [object_pos[2], y_end[2]], 
           'g-', linewidth=3, alpha=1.0, label='Object Y-axis')
    
    # Z axis (blue) - [0, 0, 1]
    z_end = object_pos + np.array([0.0, 0.0, 1.0]) * axis_length
    ax.plot([object_pos[0], z_end[0]], [object_pos[1], z_end[1]], [object_pos[2], z_end[2]], 
           'b-', linewidth=3, alpha=1.0, label='Object Z-axis')
    
    # Draw coordinate axes at each point (optional, can be slow for many points)
    if show_axes and n_points <= 110:  # Only show axes if not too many points
        axis_length = np.max(np.ptp(positions, axis=0)) * 0.05  # 5% of range
        for i in range(0, n_points, max(1, n_points // 20)):  # Show axes for ~20 points
            pos = positions[i]
            rot = rotations[i]
            
            # X axis (red)
            x_end = pos + rot[:, 0] * axis_length
            ax.plot([pos[0], x_end[0]], [pos[1], x_end[1]], [pos[2], x_end[2]], 
                   'r-', linewidth=2, alpha=0.6)
            
            # Y axis (green)
            y_end = pos + rot[:, 1] * axis_length
            ax.plot([pos[0], y_end[0]], [pos[1], y_end[1]], [pos[2], y_end[2]], 
                   'g-', linewidth=2, alpha=0.6)
            
            # Z axis (blue)
            z_end = pos + rot[:, 2] * axis_length
            ax.plot([pos[0], z_end[0]], [pos[1], z_end[1]], [pos[2], z_end[2]], 
                   'b-', linewidth=2, alpha=0.6)
    
    # Add label for object at origin
    if len(positions) > 0:
        text_offset = np.max(np.ptp(positions, axis=0)) * 0.02  # 2% of range
        ax.text(
            object_pos[0] + text_offset,
            object_pos[1] + text_offset,
            object_pos[2] + text_offset,
            'H-2A',
            fontsize=10,
            alpha=1.0,
            color='black',
            weight='bold'
        )
    
    
    # Set labels and title
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_zlabel('Z (m)', fontsize=12)
    ax.set_title(f'Camera Trajectory ({n_points} points)', fontsize=14)
    
    # Add legend
    ax.legend()
    
    # Set equal aspect ratio
    max_range = np.array([
        positions[:, 0].max() - positions[:, 0].min(),
        positions[:, 1].max() - positions[:, 1].min(),
        positions[:, 2].max() - positions[:, 2].min()
    ]).max() / 2.0
    mid_x = (positions[:, 0].max() + positions[:, 0].min()) * 0.5
    mid_y = (positions[:, 1].max() + positions[:, 1].min()) * 0.5
    mid_z = (positions[:, 2].max() + positions[:, 2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    # Save or show
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to: {output_path}")
    else:
        plt.show()
    
    plt.close()


def print_statistics(camera_data):
    """Print statistics about the camera trajectory.
    
    Args:
        camera_data: Dictionary with camera poses and metadata
    """
    positions = camera_data["camera_positions"]
    scene_ids = camera_data["scene_ids"]
    view_ids = camera_data["view_ids"]
    labels = camera_data["labels"]
    
    print("\n=== Camera Trajectory Statistics ===")
    print(f"Total number of points: {len(positions)}")
    print(f"Number of unique scenes: {len(np.unique(scene_ids))}")
    print(f"Number of unique views: {len(np.unique(view_ids))}")
    print(f"Number of unique labels: {len(np.unique(labels))}")
    
    print(f"\nPosition range:")
    print(f"  X: [{positions[:, 0].min():.3f}, {positions[:, 0].max():.3f}] m")
    print(f"  Y: [{positions[:, 1].min():.3f}, {positions[:, 1].max():.3f}] m")
    print(f"  Z: [{positions[:, 2].min():.3f}, {positions[:, 2].max():.3f}] m")
    
    # Compute total trajectory length
    if len(positions) > 1:
        diffs = np.diff(positions, axis=0)
        distances = np.linalg.norm(diffs, axis=1)
        total_length = np.sum(distances)
        print(f"\nTotal trajectory length: {total_length:.3f} m")
        print(f"Average step size: {np.mean(distances):.3f} m")
        print(f"Max step size: {np.max(distances):.3f} m")
        print(f"Min step size: {np.min(distances):.3f} m")


def main():
    
    # Load predictions
    results_path = Path("local_data/results/h2a_tele_1/results.pth.tar")
    output_path = results_path.parent / "camera_trajectory_smooth_axes.png"
    method = "final"

    predictions = load_predictions(results_path, method=method)
    
    # Extract camera poses (already sorted by scene_id and view_id)
    print("\nExtracting camera poses...")
    camera_data = extract_camera_poses(predictions)
    
    # Print statistics
    print_statistics(camera_data)
    
    # Visualize
    print(f"\nVisualizing trajectory...")
    visualize_trajectory(
        camera_data,
        output_path=output_path,
        show_axes=False,
        show_connections=False,
        color_by="time",
        smoothing=True,  # Enable/disable moving average smoothing
        smooth_window_size=15,
    )
    
    print("\nDone!")


if __name__ == "__main__":
    main()


