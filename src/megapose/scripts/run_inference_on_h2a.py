"""
Script to run inference on a custom webdataset without ground truth poses.

This script iterates through the webdataset manually (like run_inference_on_example.py)
and saves predictions in the same format used by the full evaluation pipeline.
"""

# Standard Library
import os
from collections import defaultdict
from time import perf_counter
from pathlib import Path
from typing import Dict

# Third Party
import numpy as np
import torch
import torchvision.utils as vutils
from tqdm import tqdm

# MegaPose
import megapose.datasets.datasets_cfg
from megapose.config import LOCAL_DATA_DIR, RESULTS_DIR
from megapose.evaluation.runner_utils import format_results
from megapose.inference.types import ObservationTensor, PoseEstimatesType
from megapose.inference.utils import make_detections_from_object_data
from megapose.utils.load_model import NAMED_MODELS, load_named_model
from megapose.utils.logging import get_logger, set_logging_level
from megapose.utils.tensor_collection import concatenate

logger = get_logger(__name__)

# Debug saving configuration (matching prediction_runner.py)
DEBUG_SAVE_COARSE = False
DEBUG_MAX_FRAMES = 5


def main():
    set_logging_level("info")

    # Configuration
    model_name = "megapose-1.0-RGB-multi-hypothesis"
    ds_name = "webdataset.h2a_dataset_tele_1"
    save_dir = RESULTS_DIR / "h2a_tele_1_textures"
    n_frames = None  # Set to a number to limit the number of frames processed

    logger.info(f"Loading dataset: {ds_name}")
    # Load the dataset
    scene_ds = megapose.datasets.datasets_cfg.make_scene_dataset(ds_name, load_depth=False)
    
    # Limit frames if specified
    if n_frames is not None:
        if scene_ds.frame_index is not None:
            scene_ds.frame_index = scene_ds.frame_index[:n_frames].reset_index(drop=True)
    
    logger.info(f"Dataset loaded: {len(scene_ds)} frames")

    # Get object dataset name
    _, obj_ds_name = megapose.datasets.datasets_cfg.get_obj_ds_info(ds_name)
    object_dataset = megapose.datasets.datasets_cfg.make_object_dataset(obj_ds_name)

    # Load model
    logger.info(f"Loading model: {model_name}")
    model_info = NAMED_MODELS[model_name]
    pose_estimator = load_named_model(model_name, object_dataset).cuda()
    
    # Get n_refiner_iterations from model_info
    n_refiner_iterations = model_info["inference_parameters"]["n_refiner_iterations"]

    # Setup debug directory
    debug_coarse_dir = save_dir / "debug" / "coarse_renders"
    if DEBUG_SAVE_COARSE:
        debug_coarse_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Debug images will be saved to: {debug_coarse_dir}")

    # Collect predictions
    predictions_list = defaultdict(list)

    # Track timing statistics across processed frames
    timing_stats = defaultdict(float)
    n_timed_frames = 0
    
    # Counter for debug frames saved
    debug_saved_frames = 0

    logger.info("Running inference...")
    with torch.no_grad():
        for idx in tqdm(range(len(scene_ds))):
            # Load observation
            obs = scene_ds[idx]
            
            # Skip if no object data
            if obs.object_datas is None or len(obs.object_datas) == 0:
                logger.warning(f"Skipping frame {idx}: no object data")
                continue

            # Filter object_data to only include those with bboxes
            valid_object_datas = [
                obj for obj in obs.object_datas 
                if obj.bbox_modal is not None
            ]
            if len(valid_object_datas) == 0:
                logger.warning(f"Skipping frame {idx}: no object data with bboxes")
                continue

            # Create detections from object_data (only needs bboxes, not TWO)
            detections = make_detections_from_object_data(valid_object_datas).cuda()
            
            # Create observation tensor (like run_inference_on_example.py)
            observation = ObservationTensor.from_numpy(
                obs.rgb, depth=obs.depth, K=obs.camera_data.K
            ).cuda()
            
            # Run inference pipeline with debug data enabled
            inference_params = model_info["inference_parameters"].copy()
            inference_params["return_debug_data"] = DEBUG_SAVE_COARSE

            # Synchronize for accurate end-to-end GPU latency measurement
            torch.cuda.synchronize()
            frame_start = perf_counter()
            preds, extra_data = pose_estimator.run_inference_pipeline(
                observation,
                detections=detections,
                **inference_params
            )
            torch.cuda.synchronize()
            frame_elapsed = perf_counter() - frame_start

            # Accumulate timing data (seconds)
            timing_stats["total_wall"] += frame_elapsed
            timing_stats["total_pipeline"] += float(extra_data.get("time", 0.0))

            coarse_data = extra_data.get("coarse", {}).get("data")
            if coarse_data is not None:
                timing_stats["coarse"] += float(coarse_data.get("time", 0.0))

            refiner_data = extra_data.get("refiner", {}).get("data")
            if refiner_data is not None:
                timing_stats["refiner"] += float(refiner_data.get("time", 0.0))

            n_timed_frames += 1
            
            # Save coarse debug images (input crops and renders) if enabled
            # Only save the top-K hypotheses selected by the coarse estimator
            if DEBUG_SAVE_COARSE and debug_saved_frames < DEBUG_MAX_FRAMES:
                try:
                    coarse_debug = extra_data.get("coarse", {}).get("data", {}).get("debug", {})
                    images_crop = coarse_debug.get("images_crop")
                    renders = coarse_debug.get("renders")
                    edges = coarse_debug.get("edges")
                    input_edges = coarse_debug.get("input_edges")
                    
                    # Get the filtered predictions (top-K selected by coarse estimator)
                    coarse_filtered = extra_data.get("coarse_filter", {}).get("preds")
                    
                    if images_crop is not None and renders is not None and coarse_filtered is not None:
                        # Extract bbox_id and hypothesis_id from filtered predictions
                        # These map to the (b, m) indices in the debug data
                        filtered_df = coarse_filtered.infos
                        
                        # Check that required columns exist
                        if "bbox_id" not in filtered_df.columns or "hypothesis_id" not in filtered_df.columns:
                            logger.warning(f"Missing bbox_id or hypothesis_id in filtered predictions for frame {idx}")
                            continue
                        
                        # Group by detection to save one frame per detection
                        # (bbox_id corresponds to detection index b)
                        for bbox_id in filtered_df["bbox_id"].unique():
                            if debug_saved_frames >= DEBUG_MAX_FRAMES:
                                break
                            
                            # Get all hypotheses for this detection that were selected
                            selected_hypotheses = filtered_df[filtered_df["bbox_id"] == bbox_id]
                            
                            # Save each selected hypothesis
                            for _, row in selected_hypotheses.iterrows():
                                b = int(row["bbox_id"])
                                m = int(row["hypothesis_id"])
                                
                                # Bounds checking
                                B, M = images_crop.shape[0], images_crop.shape[1]
                                if b >= B or m >= M:
                                    logger.warning(f"Index out of bounds: b={b} (max={B-1}), m={m} (max={M-1}) for frame {idx}")
                                    continue
                                
                                img = images_crop[b, m]
                                rend = renders[b, m]
                                
                                # Keep only first 3 channels if there are more
                                img_to_save = img[:3]
                                rend_to_save = rend[:3]
                                
                                base = f"frame{debug_saved_frames:04d}_det{b:03d}_hyp{m:03d}"
                                vutils.save_image(img_to_save, debug_coarse_dir / f"{base}_input.png")
                                vutils.save_image(rend_to_save, debug_coarse_dir / f"{base}_render.png")
                                
                                # Save rendered edges if available
                                if edges is not None:
                                    # edges shape: [B, M, H, W] or [B, M, n_views, H, W]
                                    edge_img = edges[b, m]  # [H, W] or [n_views, H, W]
                                    if edge_img.ndim == 2:
                                        # [H, W] -> [1, H, W] for save_image
                                        edge_to_save = edge_img.unsqueeze(0)
                                        vutils.save_image(edge_to_save, debug_coarse_dir / f"{base}_edges.png")
                                    elif edge_img.ndim == 3:
                                        # [n_views, H, W] -> save first view
                                        edge_to_save = edge_img[0].unsqueeze(0)
                                        vutils.save_image(edge_to_save, debug_coarse_dir / f"{base}_edges.png")
                                
                                # Save input edges if available
                                if input_edges is not None:
                                    # input_edges shape: [B, M, H, W]
                                    input_edge_img = input_edges[b, m]  # [H, W]
                                    input_edge_to_save = input_edge_img.unsqueeze(0)  # [1, H, W]
                                    vutils.save_image(input_edge_to_save, debug_coarse_dir / f"{base}_input_edges.png")
                            
                            # Increment frame counter once per detection
                            debug_saved_frames += 1
                except Exception as e:
                    logger.warning(f"Could not save coarse debug images for frame {idx}: {e}")

            # Extract predictions in the same format as prediction_runner
            all_preds = dict()
            
            # Final predictions
            all_preds["final"] = preds
            
            # Refiner predictions
            if "refiner" in extra_data:
                all_preds[f"refiner/iteration={n_refiner_iterations}"] = extra_data["refiner"]["preds"]
                all_preds["refiner/final"] = extra_data["refiner"]["preds"]
            
            # Coarse predictions
            if "coarse" in extra_data:
                all_preds["coarse"] = extra_data["coarse"]["preds"]
            
            # Depth refiner predictions (if available)
            if "depth_refiner" in extra_data:
                all_preds["depth_refiner"] = extra_data["depth_refiner"]["preds"]

            # Add scene_id and view_id to predictions
            scene_id = obs.infos.scene_id
            view_id = obs.infos.view_id
            for k, v in all_preds.items():
                v.infos["scene_id"] = scene_id
                v.infos["view_id"] = view_id
                # Remove mask tensor if present (matching prediction_runner behavior)
                if "mask" in v.tensors:
                    v.delete_tensor("mask")
                predictions_list[k].append(v)

    logger.info("Concatenating predictions...")
    # Concatenate predictions
    predictions = dict()
    for k, v in predictions_list.items():
        if len(v) > 0:
            predictions[k] = concatenate(v).cpu()
            logger.info(f"  {k}: {len(predictions[k])} predictions")

    # Format and save results
    logger.info("Saving results...")
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Create results dict in evaluation format
    eval_metrics = dict()  # Empty since we're not evaluating
    eval_dfs = dict()  # Empty since we're not evaluating
    results = format_results(predictions, eval_metrics, eval_dfs, print_metrics=False)
    
    # Save results
    results_path = save_dir / "results.pth.tar"
    torch.save(results, results_path)
    logger.info(f"Results saved to: {results_path}")
    
    # Also save individual components (matching evaluation.py behavior)
    torch.save(results.get("summary"), save_dir / "summary.pth.tar")
    torch.save(results.get("predictions"), save_dir / "predictions.pth.tar")
    torch.save(results.get("dfs"), save_dir / "error_dfs.pth.tar")
    torch.save(results.get("metrics"), save_dir / "metrics.pth.tar")
    
    logger.info(f"Inference completed! Predictions saved to: {save_dir}")
    logger.info(f"Available prediction keys: {list(predictions.keys())}")

    if n_timed_frames > 0:
        total_wall_ms = 1000.0 * timing_stats["total_wall"] / n_timed_frames
        total_pipeline_ms = 1000.0 * timing_stats["total_pipeline"] / n_timed_frames
        coarse_ms = 1000.0 * timing_stats["coarse"] / n_timed_frames
        refiner_ms = 1000.0 * timing_stats["refiner"] / n_timed_frames

        logger.info("----- Latency summary (average per processed frame) -----")
        logger.info(f"Frames timed: {n_timed_frames}")
        logger.info(f"Total wall-clock latency: {total_wall_ms:.2f} ms")
        logger.info(f"Total pipeline latency:   {total_pipeline_ms:.2f} ms")
        logger.info(f"Coarse estimator latency: {coarse_ms:.2f} ms")
        logger.info(f"Refiner latency:          {refiner_ms:.2f} ms")
    else:
        logger.warning("No frames were processed; latency summary is unavailable.")


if __name__ == "__main__":
    main()
