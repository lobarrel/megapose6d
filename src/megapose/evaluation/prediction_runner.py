"""
Copyright (c) 2022 Inria & NVIDIA CORPORATION & AFFILIATES. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""



# Standard Library
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional

# Third Party
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import torchvision.utils as vutils

# MegaPose
import megapose
import megapose.utils.tensor_collection as tc
from megapose.datasets.samplers import DistributedSceneSampler
from megapose.datasets.scene_dataset import SceneDataset, SceneObservation
from megapose.inference.pose_estimator import PoseEstimator
from megapose.inference.types import (
    DetectionsType,
    InferenceConfig,
    ObservationTensor,
    PoseEstimatesType,
)
from megapose.training.utils import CudaTimer
from megapose.utils.distributed import get_rank, get_tmp_dir, get_world_size
from megapose.utils.logging import get_logger

logger = get_logger(__name__)


DEBUG_SAVE_COARSE = False
DEBUG_COARSE_DIR = Path("local_data/debug/coarse_renders")
DEBUG_MAX_FRAMES = 5


class PredictionRunner:
    def __init__(
        self,
        scene_ds: SceneDataset,
        inference_cfg: InferenceConfig,
        batch_size: int = 1,
        n_workers: int = 4,
    ) -> None:

        self.inference_cfg = inference_cfg
        self.rank = get_rank()
        self.world_size = get_world_size()
        self.tmp_dir = get_tmp_dir()

        sampler = DistributedSceneSampler(scene_ds, num_replicas=self.world_size, rank=self.rank)
        self.sampler = sampler
        self.scene_ds = scene_ds
        dataloader = DataLoader(
            scene_ds,
            batch_size=batch_size,
            num_workers=n_workers,
            sampler=sampler,
            collate_fn=SceneObservation.collate_fn,
        )

        self.batch_size = batch_size
        self.load_depth = scene_ds.load_depth
        self.dataloader = dataloader

        # Counter for how many frames of debug data we have saved so far
        self._debug_saved_frames = 0


    def run_inference_pipeline(
        self,
        pose_estimator: PoseEstimator,
        obs_tensor: ObservationTensor,
        gt_detections: DetectionsType,
        initial_estimates: Optional[PoseEstimatesType] = None,
    ) -> Dict[str, PoseEstimatesType]:
        """Runs inference pipeline, extracts the results.

        Returns: A dict with keys
            - 'final': final preds
            - 'refiner/final': preds at final refiner iteration (before depth refinement)
            - 'depth_refinement': preds after depth refinement.


        """

        if self.inference_cfg.detection_type == "gt":
            detections = gt_detections
            run_detector = False
        elif self.inference_cfg.detection_type == "detector":
            detections = None
            run_detector = True
        else:
            raise ValueError(f"Unknown detection type {self.inference_cfg.detection_type}")

        coarse_estimates = None
        if self.inference_cfg.coarse_estimation_type == "external":
            # TODO (ylabbe): This is hacky, clean this for modelnet eval.
            coarse_estimates = initial_estimates
            coarse_estimates = megapose.inference.utils.add_instance_id(coarse_estimates)
            coarse_estimates.infos["instance_id"] = 0
            run_detector = False

        t = time.time()
        preds, extra_data = pose_estimator.run_inference_pipeline(
            obs_tensor,
            detections=detections,
            run_detector=run_detector,
            coarse_estimates=coarse_estimates,
            n_refiner_iterations=self.inference_cfg.n_refiner_iterations,
            n_pose_hypotheses=self.inference_cfg.n_pose_hypotheses,
            run_depth_refiner=self.inference_cfg.run_depth_refiner,
            bsz_images=self.inference_cfg.bsz_images,
            bsz_objects=self.inference_cfg.bsz_objects,
            return_debug_data=DEBUG_SAVE_COARSE,
        )
        elapsed = time.time() - t

        # Optionally save coarse debug images (input crops and renders)
        if DEBUG_SAVE_COARSE:
            try:
                coarse_debug = extra_data.get("coarse", {}).get("data", {}).get("debug", {})
                images_crop = coarse_debug.get("images_crop")
                renders = coarse_debug.get("renders")
                if images_crop is not None and renders is not None:
                    self._save_coarse_debug(images_crop, renders)
            except Exception as e:
                logger.warning(f"Could not save coarse debug images: {e}")

        # TODO (lmanuelli): Process this into a dict with keys like
        # - 'refiner/iteration=1`
        # - 'refiner/iteration=5`
        # - `depth_refiner`
        # Note: Since we support multi-hypotheses we need to potentially
        # go back and extract out the 'refiner/iteration=1`, `refiner/iteration=5` things for the ones that were actually the highest scoring at the end.

        all_preds = dict()
        data_TCO_refiner = extra_data["refiner"]["preds"]

        all_preds = {
            "final": preds,
            f"refiner/iteration={self.inference_cfg.n_refiner_iterations}": data_TCO_refiner,
            "refiner/final": data_TCO_refiner,
            "coarse": extra_data["coarse"]["preds"],
        }

        if self.inference_cfg.run_depth_refiner:
            all_preds[f"depth_refiner"] = extra_data["depth_refiner"]["preds"]

        # Remove any mask tensors
        for k, v in all_preds.items():
            v.infos["scene_id"] = np.unique(gt_detections.infos["scene_id"]).item()
            v.infos["view_id"] = np.unique(gt_detections.infos["view_id"]).item()
            if "mask" in v.tensors:
                v.delete_tensor("mask")

        return all_preds

    def get_predictions(self, pose_estimator: PoseEstimator) -> Dict[str, PoseEstimatesType]:
        """Runs predictions

        Returns: A dict with keys
            - 'refiner/iteration=1`
            - 'refiner/iteration=5`
            - 'depth_refiner'

            With the predictions at the various settings/iterations.


        """

        predictions_list = defaultdict(list)
        for n, data in enumerate(tqdm(self.dataloader)):

            # data is a dict
            rgb = data["rgb"]
            depth = data["depth"]
            K = data["cameras"].K
            gt_detections = data["gt_detections"].cuda()

            initial_data = None
            if data["initial_data"]:
                initial_data = data["initial_data"].cuda()

            obs_tensor = ObservationTensor.from_torch_batched(rgb, depth, K)
            obs_tensor = obs_tensor.cuda()

            # GPU warmup for timing
            if n == 0:
                with torch.no_grad():
                    self.run_inference_pipeline(
                        pose_estimator, obs_tensor, gt_detections, initial_estimates=initial_data
                    )

            cuda_timer = CudaTimer()
            cuda_timer.start()
            with torch.no_grad():
                all_preds = self.run_inference_pipeline(
                    pose_estimator, obs_tensor, gt_detections, initial_estimates=initial_data
                )
            cuda_timer.end()
            duration = cuda_timer.elapsed()

            for k, v in all_preds.items():
                predictions_list[k].append(v)

        # Concatenate the lists of PandasTensorCollections
        predictions = dict()
        for k, v in predictions_list.items():
            predictions[k] = tc.concatenate(v)

        return predictions

    def _save_coarse_debug(self, images_crop: torch.Tensor, renders: torch.Tensor) -> None:
        """Save a few examples of coarse input crops and renderings to disk.

        Args:
            images_crop: [B, M, C, H, W] tensor of input image crops.
            renders: [B, M, C, H, W] tensor of rendered images.
        """

        if self._debug_saved_frames >= DEBUG_MAX_FRAMES:
            return

        DEBUG_COARSE_DIR.mkdir(parents=True, exist_ok=True)

        # Ensure we only save RGB channels (ignore masks or extra channels if present)
        B, M = images_crop.shape[0], images_crop.shape[1]

        for b in range(B):
            if self._debug_saved_frames >= DEBUG_MAX_FRAMES:
                break

            for m in range(M):
                img = images_crop[b, m]
                rend = renders[b, m]

                # Keep only first 3 channels if there are more
                img_to_save = img[:3]
                rend_to_save = rend[:3]

                base = f"frame{self._debug_saved_frames:04d}_hyp{m:03d}"
                vutils.save_image(img_to_save, DEBUG_COARSE_DIR / f"{base}_input.png")
                vutils.save_image(rend_to_save, DEBUG_COARSE_DIR / f"{base}_render.png")

            self._debug_saved_frames += 1
