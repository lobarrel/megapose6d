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
import io
import json
import tarfile
from functools import partial
from hashlib import sha1
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Union

# Third Party
import imageio
import numpy as np
import pandas as pd
import webdataset as wds
from torch.utils.data import DataLoader
from tqdm import tqdm

# MegaPose
from megapose.datasets.samplers import ListSampler
from megapose.datasets.scene_dataset import (
    CameraData,
    DataJsonType,
    IterableSceneDataset,
    ObjectData,
    ObservationInfos,
    SceneDataset,
    SceneObservation,
)
from megapose.utils.logging import get_logger
from megapose.utils.webdataset import tarfile_to_samples


def simple_collate_fn(batch: Any) -> Any:
    return batch


def write_scene_ds_as_wds(
    scene_ds: SceneDataset,
    wds_dir: Path,
    n_reading_workers: int = 8,
    maxcount: int = 1000,
    shard_format: str = "shard-%08d.tar",
    keep_labels_set: Optional[Set] = None,
    n_max_frames: Optional[int] = None,
    frame_ids: Optional[List[int]] = None,
    depth_scale: int = 1000,
) -> None:

    assert scene_ds.frame_index is not None

    wds_dir.mkdir(exist_ok=True, parents=True)
    frame_index = scene_ds.frame_index.copy()
    shard_writer = wds.ShardWriter(str(wds_dir / shard_format), maxcount=maxcount, start_shard=0)

    sampler = None
    n_frames = len(scene_ds)
    if frame_ids is not None:
        sampler = ListSampler(frame_ids)
        n_frames = len(frame_ids)

    iterator = DataLoader(
        scene_ds,
        num_workers=n_reading_workers,
        batch_size=1,
        collate_fn=simple_collate_fn,
        shuffle=False,
        sampler=sampler,
    )

    n_frames = 0
    for idx, data in tqdm(enumerate(iterator), total=n_frames):
        obs: SceneObservation = data[0]
        assert obs.rgb is not None

        if keep_labels_set is not None:
            assert obs.object_datas is not None
            object_labels = set([obj.label for obj in obs.object_datas])
            n_objects_valid = len(object_labels.intersection(keep_labels_set))
            if n_objects_valid == 0:
                continue

        key = sha1(obs.rgb.data).hexdigest()
        sample: Dict[str, Any] = {
            "__key__": key,
        }
        if obs.rgb is not None:
            sample["rgb.png"] = obs.rgb
        if obs.segmentation is not None:
            sample["segmentation.png"] = obs.segmentation
        if obs.depth is not None:
            sample["depth.png"] = np.array(obs.depth * depth_scale, dtype=np.int32)
        if obs.infos is not None:
            sample["infos.json"] = obs.infos.to_json()
        if obs.object_datas is not None:
            sample["object_datas.json"] = [obj.to_json() for obj in obs.object_datas]
        if obs.camera_data is not None:
            sample["camera_data.json"] = obs.camera_data.to_json()

        shard_writer.write(sample)
        n_frames += 1
        frame_index.loc[idx, "key"] = key
        frame_index.loc[idx, "shard_fname"] = Path(shard_writer.fname).name
        if n_max_frames is not None and n_frames > n_max_frames:
            break
    frame_index = frame_index.loc[:, ["scene_id", "view_id", "key", "shard_fname"]]
    shard_writer.close()
    frame_index.to_feather(wds_dir / "frame_index.feather")
    ds_infos = dict(
        depth_scale=depth_scale,
    )
    (wds_dir / "infos.json").write_text(json.dumps(ds_infos))
    return


def generate_frame_index_from_tar_files(wds_dir: Path) -> pd.DataFrame:
    """
    Generate frame_index by scanning tar files in the webdataset directory.
    
    This function scans all .tar files and extracts scene_id, view_id, key, and shard_fname
    from each sample's infos.json file.
    
    Args:
        wds_dir: Path to the webdataset directory
        
    Returns:
        DataFrame with columns: scene_id, view_id, key, shard_fname
    """
    logger = get_logger(__name__)
    logger.info(f"Generating frame_index from tar files in {wds_dir}")
    
    frame_data = []
    tar_files = sorted([f for f in wds_dir.iterdir() if f.suffix == ".tar"])
    
    for tar_file in tqdm(tar_files, desc="Scanning tar files"):
        try:
            with tarfile.open(tar_file) as tar:
                # Get all member names
                members = tar.getnames()
                # Extract unique keys by looking for .infos.json files
                # Member names are like "key.rgb.png", "key.infos.json", etc.
                keys = set()
                for member_name in members:
                    if member_name.endswith(".infos.json"):
                        # Extract key: everything before ".infos.json"
                        key = member_name[:-len(".infos.json")]
                        keys.add(key)
                
                # For each key, extract scene_id and view_id from infos.json
                for key in keys:
                    try:
                        infos_file = tar.extractfile(f"{key}.infos.json")
                        if infos_file is not None:
                            infos_data = json.loads(infos_file.read())
                            scene_id = infos_data.get("scene_id", 0)
                            view_id = infos_data.get("view_id", 0)
                            frame_data.append({
                                "scene_id": scene_id,
                                "view_id": view_id,
                                "key": key,
                                "shard_fname": tar_file.name,
                            })
                    except (KeyError, json.JSONDecodeError, tarfile.TarError) as e:
                        logger.warning(f"Could not extract infos for key {key} in {tar_file.name}: {e}")
                        continue
        except Exception as e:
            logger.warning(f"Error processing {tar_file.name}: {e}")
            continue
    
    if len(frame_data) == 0:
        raise ValueError(f"No valid samples found in tar files in {wds_dir}")
    
    frame_index = pd.DataFrame(frame_data)
    logger.info(f"Generated frame_index with {len(frame_index)} samples")
    
    # Save the generated frame_index
    frame_index_path = wds_dir / "frame_index.feather"
    frame_index.to_feather(frame_index_path)
    logger.info(f"Saved frame_index to {frame_index_path}")
    
    return frame_index


def load_scene_ds_obs(
    sample: Dict[str, Union[bytes, str]],
    depth_scale: float = 1000.0,
    load_depth: bool = False,
    label_format: str = "{label}",
) -> SceneObservation:

    assert isinstance(sample["rgb.png"], bytes)
    assert isinstance(sample["camera_data.json"], bytes)
    assert isinstance(sample["infos.json"], bytes)

    rgb = np.array(imageio.imread(io.BytesIO(sample["rgb.png"])))
    if rgb.ndim == 2:
        # Grayscale images (e.g. SPEED lightbox): expand to fake RGB
        rgb = np.repeat(rgb[..., None], 3, axis=-1)

    # Segmentation is optional: only load if present
    segmentation = None
    if "segmentation.png" in sample and isinstance(sample["segmentation.png"], bytes):
        segmentation = np.array(imageio.imread(io.BytesIO(sample["segmentation.png"])))
        segmentation = np.asarray(segmentation, dtype=np.uint32)

    # Depth is optional unless explicitly requested via load_depth
    depth = None
    if load_depth and "depth.png" in sample and isinstance(sample["depth.png"], bytes):
        depth = imageio.imread(io.BytesIO(sample["depth.png"]))
        depth = np.asarray(depth, dtype=np.float32)
        depth /= depth_scale

    object_datas_json: List[DataJsonType] = json.loads(sample["object_datas.json"])  # type: ignore[arg-type]
    object_datas = [ObjectData.from_json(d) for d in object_datas_json]
    for obj in object_datas:
        obj.label = label_format.format(label=obj.label)

    camera_data = CameraData.from_json(sample["camera_data.json"])  # type: ignore[arg-type]
    infos = ObservationInfos.from_json(sample["infos.json"])  # type: ignore[arg-type]

    return SceneObservation(
        rgb=rgb,
        depth=depth,
        segmentation=segmentation,
        infos=infos,
        object_datas=object_datas,
        camera_data=camera_data,
    )


class WebSceneDataset(SceneDataset):
    def __init__(
        self,
        wds_dir: Path,
        load_depth: bool = True,
        load_segmentation: bool = True,
        label_format: str = "{label}",
        load_frame_index: bool = False,
    ):
        try:
            ds_infos = json.loads((wds_dir / "infos.json").read_text())
            self.depth_scale = ds_infos["depth_scale"]
        except FileNotFoundError:
            self.depth_scale = 1000
        self.label_format = label_format
        self.wds_dir = wds_dir

        frame_index = None
        if load_frame_index:
            frame_index_path = wds_dir / "frame_index.feather"
            if frame_index_path.exists():
                frame_index = pd.read_feather(frame_index_path)
            else:
                # Try to generate frame_index from tar files
                logger = get_logger(__name__)
                logger.warning(
                    f"frame_index.feather not found in {wds_dir}. "
                    "Attempting to generate it from tar files..."
                )
                try:
                    frame_index = generate_frame_index_from_tar_files(wds_dir)
                except Exception as e:
                    raise FileNotFoundError(
                        f"Could not load or generate frame_index for webdataset at {wds_dir}. "
                        f"Please ensure frame_index.feather exists or tar files are accessible. "
                        f"Error: {e}"
                    ) from e

        super().__init__(
            frame_index=frame_index, load_depth=load_depth, load_segmentation=load_segmentation
        )

    def get_tar_list(self) -> List[str]:
        tar_files = [str(x) for x in self.wds_dir.iterdir() if x.suffix == ".tar"]
        tar_files.sort()
        return tar_files

    def __getitem__(self, idx: int) -> SceneObservation:
        assert self.frame_index is not None
        row = self.frame_index.iloc[idx]
        shard_fname, key = row.shard_fname, row.key
        tar = tarfile.open(self.wds_dir / shard_fname)

        sample: Dict[str, Union[bytes, str]] = dict()
        required_keys: List[str] = [
            "rgb.png",
            "infos.json",
            "object_datas.json",
            "camera_data.json",
        ]

        # Extract required keys (must exist)
        for k in required_keys:
            tar_file = tar.extractfile(f"{key}.{k}")
            assert tar_file is not None, f"Required file {key}.{k} not found in tar"
            sample[k] = tar_file.read()
        
        # Extract optional keys (may not exist)
        optional_keys: List[str] = []
        if self.load_segmentation:
            optional_keys.append("segmentation.png")
        if self.load_depth:
            optional_keys.append("depth.png")
        
        for k in optional_keys:
            try:
                tar_file = tar.extractfile(f"{key}.{k}")
                if tar_file is not None:
                    sample[k] = tar_file.read()
            except KeyError:
                # File doesn't exist in tar, which is okay for optional files
                pass

        obs = load_scene_ds_obs(sample, load_depth=self.load_depth)
        tar.close()
        return obs


class IterableWebSceneDataset(IterableSceneDataset):
    def __init__(self, web_scene_dataset: WebSceneDataset, buffer_size: int = 1, deterministic: bool = False):
        self.web_scene_dataset = web_scene_dataset
        self.deterministic = deterministic

        load_scene_ds_obs_ = partial(
            load_scene_ds_obs,
            depth_scale=self.web_scene_dataset.depth_scale,
            load_depth=self.web_scene_dataset.load_depth,
            label_format=self.web_scene_dataset.label_format,
        )

        def load_scene_ds_obs_iterator(
            samples: Iterator[SceneObservation],
        ) -> Iterator[SceneObservation]:
            for sample in samples:
                yield load_scene_ds_obs_(sample)

        pipeline_steps = [
            wds.ResampledShards(self.web_scene_dataset.get_tar_list()),
            tarfile_to_samples(),
            load_scene_ds_obs_iterator,
        ]
        # Only shuffle if not in deterministic mode
        if not deterministic:
            pipeline_steps.append(wds.shuffle(buffer_size))
        
        self.datapipeline = wds.DataPipeline(*pipeline_steps)

    def __iter__(self) -> Iterator[SceneObservation]:
        return iter(self.datapipeline)
