import argparse
import torch
import numpy as np
import cv2
import trimesh
from pathlib import Path
from scipy.spatial.transform import Rotation as R

# MegaPose imports
import megapose
import megapose.datasets.datasets_cfg

# CONFIGURATION
VISUALIZE = True
VISUALIZE_COARSE = False
VISUALIZE_GT = True
NUM_OF_FRAMES = 20  # Number of frames to visualize (None to visualize all)

RESULTS_PATH = Path("local_data/results/multi_spacecraft_eval/webdataset.multi_spacecraft_test/gt+SO3_grid/results.pth.tar")
DATASET_NAME = "webdataset.multi_spacecraft_test"
OBJ_DS_NAME = "multi_spacecraft_meshes"

# RESULTS_PATH = Path("local_data/results/h2a_tele_1_textures/results.pth.tar")
# DATASET_NAME = "webdataset.h2a_dataset_tele_1"
# OBJ_DS_NAME = "h2a_mesh"

OUTPUT_DIR = RESULTS_PATH.parent / "pose_visualizations"


def draw_axes_on_image(image, M_ext, K, axis_length=5, axis_colors=None):
    """
    Draw xyz axes on an image based on the predicted pose.
    
    Args:
        image: RGB image as numpy array (H, W, 3)
        M_ext: 4x4 transformation matrix TCO (object to camera)
        K: 3x3 camera intrinsics matrix
        axis_length: Length of axes in meters
    
    Returns:
        Image with axes drawn
    """
    # Define axis points in object frame: origin and unit vectors
    axis_points_obj = np.array([
        [0, 0, 0],           # origin
        [axis_length, 0, 0],  # X axis endpoint
        [0, axis_length, 0],  # Y axis endpoint
        [0, 0, axis_length],  # Z axis endpoint
    ], dtype=np.float32).astype(np.float64)
    
    # Extract rotation matrix and translation vector
    R = M_ext[:3, :3]
    tvec = M_ext[:3, 3].reshape(3, 1)
    rvec, _ = cv2.Rodrigues(R)
    
    # Project points to image coordinates
    points_2d = cv2.projectPoints(axis_points_obj, rvec, tvec, K.astype(np.float64), None)
    points_2d = points_2d[0].reshape(-1, 2)
    
    # Extract origin and axis endpoints
    origin = tuple(points_2d[0].astype(int))
    x_end = tuple(points_2d[1].astype(int))
    y_end = tuple(points_2d[2].astype(int))
    z_end = tuple(points_2d[3].astype(int))
    
    # Create a copy of the image to draw on
    img_with_axes = image.copy()

    # Default axis colors in BGR if not provided
    if axis_colors is None:
        # X axis in red, Y in green, Z in blue
        axis_colors = {
            "x": (255, 0, 0),
            "y": (0, 255, 0),
            "z": (0, 0, 255),
        }

    # Draw axes lines (thickness=3)
    cv2.line(img_with_axes, origin, x_end, axis_colors["x"], 3)
    cv2.line(img_with_axes, origin, y_end, axis_colors["y"], 3)
    cv2.line(img_with_axes, origin, z_end, axis_colors["z"], 3)
    
    return img_with_axes


def draw_3d_bbox_on_image(image, M_ext, K, mesh_vertices, bbox_color=(0, 255, 0)):
    """
    Draw a 3D bounding box on an image by projecting the mesh bounding box.
    
    Args:
        image: RGB image as numpy array (H, W, 3)
        M_ext: 4x4 transformation matrix TCO (object to camera)
        K: 3x3 camera intrinsics matrix
        mesh_vertices: (N, 3) array of mesh vertices in object frame
    
    Returns:
        Image with 3D bounding box drawn
    """

    min_vals = mesh_vertices.min(axis=0)
    max_vals = mesh_vertices.max(axis=0)

    corners_3d = np.array([
        [min_vals[0], min_vals[1], min_vals[2]],
        [min_vals[0], min_vals[1], max_vals[2]],
        [min_vals[0], max_vals[1], min_vals[2]],
        [min_vals[0], max_vals[1], max_vals[2]],
        [max_vals[0], min_vals[1], min_vals[2]],
        [max_vals[0], min_vals[1], max_vals[2]],
        [max_vals[0], max_vals[1], min_vals[2]],
        [max_vals[0], max_vals[1], max_vals[2]],
    ], dtype=np.float64)

    # Extract rotation matrix and translation vector
    R = M_ext[:3, :3]
    tvec = M_ext[:3, 3].reshape(3, 1)
    rvec, _ = cv2.Rodrigues(R)
    
    # Project to 2D 
    corners_2d, _ = cv2.projectPoints(corners_3d, rvec, tvec, K.astype(np.float64), None)
    corners_2d = corners_2d.reshape(-1, 2)
    
    # Create a copy of the image to draw on
    img_with_bbox = image.copy()

    # Draw edges
    edges = [
        (0,1),(1,3),(3,2),(2,0),
        (4,5),(5,7),(7,6),(6,4),
        (0,4),(1,5),(2,6),(3,7)
    ]

    # Draw edges
    thickness = 2
    h, w = image.shape[:2]
    
    for i, j in edges:
        p1 = tuple(corners_2d[i].astype(int))
        p2 = tuple(corners_2d[j].astype(int))
        cv2.line(img_with_bbox, p1, p2, bbox_color, thickness)
    
    return img_with_bbox


def pose_to_quaternion_translation(pose_matrix):
    """Convert 4x4 pose matrix to quaternion and translation vector.
    
    Args:
        pose_matrix: 4x4 transformation matrix (TCO format)
        
    Returns:
        tuple: (quaternion as [x, y, z, w], translation as [x, y, z])
    """
    # Extract rotation matrix (3x3) and translation vector (3,)
    R_matrix = pose_matrix[:3, :3]
    t_vector = pose_matrix[:3, 3]
    
    # Convert rotation matrix to quaternion using scipy
    # scipy uses [x, y, z, w] format
    rotation = R.from_matrix(R_matrix)
    quaternion = rotation.as_quat()  # Returns [x, y, z, w]
    
    return quaternion, t_vector


def extract_predictions_data(final_predictions):
    """Extract basic prediction data: label, scene_id, and predicted pose.
    
    Args:
        final_predictions: PandasTensorCollection with predictions
        
    Returns:
        List of dicts, each containing label, scene_id, view_id, pose, quaternion, and translation
    """
    predictions_data = []
    
    for idx in range(len(final_predictions)):
        row = final_predictions.infos.iloc[idx]
        pose = final_predictions.poses[idx]  # 4x4 transformation matrix
        
        # Convert pose to numpy if it's a tensor
        pose_np = pose.numpy() if isinstance(pose, torch.Tensor) else pose
        
        # Convert to quaternion and translation
        quaternion, translation = pose_to_quaternion_translation(pose_np)
        
        predictions_data.append({
            "label": row["label"],
            "scene_id": row["scene_id"],
            "view_id": row["view_id"],
            "pose": pose_np,
            "quaternion": quaternion,  # [x, y, z, w]
            "translation": translation,  # [x, y, z]
        })
    
    return predictions_data


def visualize_predictions(final_predictions, dataset_name, obj_ds_name, output_dir, coarse_pose_map=None):
    """Load datasets and create visualizations for predictions.
    
    Args:
        final_predictions: PandasTensorCollection with predictions
        dataset_name: Name of the scene dataset
        obj_ds_name: Name of the object dataset
        output_dir: Directory to save visualization images
    """
    # Load scene dataset to get images and camera intrinsics
    print(f"Loading scene dataset: {dataset_name}")
    scene_ds = megapose.datasets.datasets_cfg.make_scene_dataset(
        dataset_name, load_depth=False
    )
    
    # Load object dataset to get meshes
    print("Loading object dataset...")
    obj_ds = megapose.datasets.datasets_cfg.make_object_dataset(obj_ds_name)
    
    # Create a cache for loaded meshes
    mesh_cache = {}
    
    def get_mesh_vertices(label):
        """Get mesh vertices for an object label."""
        if label in mesh_cache:
            return mesh_cache[label]
        
        # Get object from dataset
        try:
            obj = obj_ds.get_object_by_label(label)
        except KeyError:
            print(f"  Warning: Object {label} not found in object dataset")
            return None
        
        # Load mesh
        mesh_path = Path(obj.mesh_path)
        if not mesh_path.exists():
            print(f"  Warning: Mesh file not found: {mesh_path}")
            return None
        
        mesh = trimesh.load(str(mesh_path), process=False)
        # Handle trimesh.Scene
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate(
                tuple(trimesh.Trimesh(vertices=g.vertices, faces=g.faces)
                      for g in mesh.geometry.values())
            )
        
        # Get vertices and apply scale
        vertices = np.array(mesh.vertices) * obj.scale
        mesh_cache[label] = vertices
        return vertices
    
    # Create output directory for images
    output_dir.mkdir(exist_ok=True, parents=True)
    print(f"Saving images to: {output_dir}")
    
    # Determine how many frames to process
    num_frames_to_process = len(final_predictions)
    if NUM_OF_FRAMES is not None:
        num_frames_to_process = min(NUM_OF_FRAMES, len(final_predictions))
        print(f"Processing first {num_frames_to_process} frames (NUM_OF_FRAMES={NUM_OF_FRAMES})")
    
    # Process each prediction
    for idx in range(num_frames_to_process):
        row = final_predictions.infos.iloc[idx]
        pose = final_predictions.poses[idx]  # 4x4 transformation matrix (refined pose)
        scene_id = row["scene_id"]
        view_id = row["view_id"]
        label = row["label"]
        instance_id = row.get("instance_id", 0)
        pose_score = row.get("pose_score", row.get("score", 0.0))

        print(f"\n[{idx+1}/{num_frames_to_process}] Scene {scene_id}, View {view_id}, Object {label}, Instance {instance_id}")
        print(f"  Score (refined): {pose_score:.4f}")
        
        # Load the corresponding image and camera data
        try:
            # Convert scene_id and view_id to strings for consistent comparison
            scene_id_str = str(scene_id)
            view_id_str = str(view_id)
            
            # Find the frame index
            frame_pos = None
            for i in range(len(scene_ds.frame_index)):
                row_frame = scene_ds.frame_index.iloc[i]
                if str(row_frame["scene_id"]) == scene_id_str and str(row_frame["view_id"]) == view_id_str:
                    frame_pos = i
                    break
            
            if frame_pos is None:
                print(f"  Warning: No frame found for scene_id={scene_id}, view_id={view_id}")
                continue
            
            # Load observation
            try:
                obs = scene_ds[frame_pos]
            except Exception as e:
                print(f"  Error loading observation at position {frame_pos}: {e}")
                continue
            
            rgb = obs.rgb
            K = obs.camera_data.K
            
            if K is None:
                print(f"  Warning: Camera intrinsics K not available")
                continue
            
            # Convert pose to numpy if it's a tensor
            pose_np = pose.numpy() if isinstance(pose, torch.Tensor) else pose

            # Start with original RGB image
            rgb_with_vis = rgb.copy()

            # Optionally draw ground truth pose if available
            gt_pose_np = None
            if VISUALIZE_GT and obs.object_datas is not None:
                # Find the matching GT object by label (and optionally instance_id)
                for obj_data in obs.object_datas:
                    if obj_data.label == label:
                        # Convert TWO (object to world) to TCO (object to camera)
                        # TCO = inv(TWC) @ TWO
                        TWC = np.array(obs.camera_data.TWC.matrix, dtype=np.float64)
                        TWO = np.array(obj_data.TWO.matrix, dtype=np.float64)
                        TCW = np.linalg.inv(TWC)
                        TCO_gt = TCW @ TWO
                        gt_pose_np = TCO_gt
                        break

            if VISUALIZE_GT and gt_pose_np is not None:
                try:
                    # GT pose axes in purple/pink colors
                    gt_axis_colors = {
                        "x": (255, 135, 0),
                        "y": (135, 255, 135), 
                        "z": (0, 135, 255), 
                    }
                    rgb_with_vis = draw_axes_on_image(
                        rgb_with_vis, gt_pose_np, K, axis_length=5, axis_colors=gt_axis_colors
                    )
                    
                    # GT pose bounding box in cyan
                    mesh_vertices = get_mesh_vertices(label)
                    if mesh_vertices is not None:
                        rgb_with_vis = draw_3d_bbox_on_image(
                            rgb_with_vis, gt_pose_np, K, mesh_vertices, bbox_color=(182, 182, 182)
                        )  # cyan bbox
                    else:
                        print(f"  Warning: Could not load mesh for {label}, skipping GT bbox")
                except Exception as e:
                    print(f"  Error drawing GT pose: {e}")

            # Optionally draw coarse (initial) pose hypothesis if available
            coarse_pose_np = None
            if coarse_pose_map is not None and VISUALIZE_COARSE:
                key = (scene_id, view_id, label, instance_id)
                if key in coarse_pose_map:
                    coarse_pose_np = coarse_pose_map[key]

            if VISUALIZE_COARSE and coarse_pose_np is not None:
                try:
                    # Coarse pose bounding box
                    mesh_vertices = get_mesh_vertices(label)
                    if mesh_vertices is not None:
                        rgb_with_vis = draw_3d_bbox_on_image(
                            rgb_with_vis, coarse_pose_np, K, mesh_vertices, bbox_color=(0, 165, 255)
                        )  # orange bbox
                    else:
                        print(f"  Warning: Could not load mesh for {label}, skipping coarse bbox")
                except Exception as e:
                    print(f"  Error drawing coarse pose: {e}")

            # Draw refined pose (final prediction) on top
            try:
                rgb_with_vis = draw_axes_on_image(rgb_with_vis, pose_np, K)
            except Exception as e:
                print(f"  Error drawing axes: {e}")
                continue

            # Draw 3D bounding box for refined pose
            try:
                mesh_vertices = get_mesh_vertices(label)
                if mesh_vertices is not None:
                    rgb_with_vis = draw_3d_bbox_on_image(
                        rgb_with_vis, pose_np, K, mesh_vertices
                    )
                else:
                    print(f"  Warning: Could not load mesh for {label}, skipping refined bbox")
            except Exception as e:
                print(f"  Error drawing bounding box: {e}")
                import traceback
                traceback.print_exc()
            
            # Save the image
            output_filename = output_dir / f"scene_{scene_id}_view_{view_id}_obj_{label}.png"
            cv2.imwrite(str(output_filename), cv2.cvtColor(rgb_with_vis, cv2.COLOR_RGB2BGR))
            print(f"  Saved: {output_filename.name}")
            
        except Exception as e:
            print(f"  Error processing scene_id={scene_id}, view_id={view_id}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\nDone! Visualizations saved to: {output_dir}")


def main():    
    # Load results
    results_path = RESULTS_PATH
    if not results_path.exists():
        print(f"Results file not found: {results_path}")
        return
    
    results = torch.load(results_path, map_location="cpu")
    
    # Get final predictions
    final_predictions = results["predictions"]["final"]

    # Try to get coarse predictions (all coarse hypotheses)
    coarse_predictions = None
    if "predictions" in results and "coarse" in results["predictions"]:
        coarse_predictions = results["predictions"]["coarse"]
    else:
        # Backward compatibility if structure is slightly different
        if "coarse" in results:
            coarse_predictions = results["coarse"]

    # Build a map from (scene_id, view_id, label, instance_id) to best coarse pose
    coarse_pose_map = None
    if VISUALIZE_COARSE and coarse_predictions is not None:
        try:
            df_c = coarse_predictions.infos
            if "instance_id" not in df_c.columns:
                print("  Warning: 'instance_id' not found in coarse predictions, coarse poses will not be visualized.")
            elif "coarse_logit" not in df_c.columns:
                print("  Warning: 'coarse_logit' not found in coarse predictions, coarse poses will not be visualized.")
            else:
                group_cols = ["scene_id", "view_id", "label", "instance_id"]
                idx_max = df_c.groupby(group_cols)["coarse_logit"].idxmax()

                # Build mapping
                coarse_pose_map = {}
                for i, idx_row in enumerate(idx_max):
                    row = df_c.loc[idx_row]
                    key = (row["scene_id"], row["view_id"], row["label"], row["instance_id"])
                    pose = coarse_predictions.poses[idx_row]
                    pose_np = pose.numpy() if isinstance(pose, torch.Tensor) else pose
                    coarse_pose_map[key] = pose_np

                print(f"Loaded coarse pose hypotheses for {len(coarse_pose_map)} instances.")
        except Exception as e:
            print(f"Error while building coarse_pose_map, coarse poses will not be visualized: {e}")
            coarse_pose_map = None
    
    # Extract basic prediction data (always done)
    print(f"Extracting prediction data from {len(final_predictions)} predictions...")
    predictions_data = extract_predictions_data(final_predictions)
    
    # Print all predictions with quaternion and translation
    print(f"\n=== Predictions ===")
    for i, pred_data in enumerate(predictions_data):
        print(f"\n[{i+1}/{len(predictions_data)}] label={pred_data['label']}, scene_id={pred_data['scene_id']}, view_id={pred_data['view_id']}")
        print(f"  Rotation: [{pred_data['quaternion'][0]:.6f}, {pred_data['quaternion'][1]:.6f}, {pred_data['quaternion'][2]:.6f}, {pred_data['quaternion'][3]:.6f}]")
        print(f"  Translation: [{pred_data['translation'][0]:.6f}, {pred_data['translation'][1]:.6f}, {pred_data['translation'][2]:.6f}]")
    
    # Optionally create visualizations
    if VISUALIZE:
        visualize_predictions(final_predictions, DATASET_NAME, OBJ_DS_NAME, OUTPUT_DIR, coarse_pose_map=coarse_pose_map)
    else:
        print("\nVisualization skipped (VISUALIZE=False). Set VISUALIZE=True to generate images.")
    
    return predictions_data


if __name__ == "__main__":
    main()
