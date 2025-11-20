# MegaPose Evaluation Documentation

## EvalConfig Documentation

### Class: `EvalConfig`

The `EvalConfig` dataclass is the main configuration object for running MegaPose evaluation on a single dataset with a single detection/coarse estimation combination.

#### Network Configuration

##### `detector_run_id: str = "bop_pbr"`
- **Description**: Run ID for the detector model to load
- **Usage**: Used when `inference.detection_type="detector"`
- **Special Values**: 
  - `"bop_pbr"`: Automatically resolves to the appropriate PBR-trained detector for the dataset (see `PBR_DETECTORS` mapping in `bop_config.py`)
  - Can be any valid detector run ID from the model registry
- **Note**: This field is always required (not Optional), but is only used when `detection_type="detector"`. When using ground truth detections, the detector model is not loaded regardless of this value.

##### `coarse_run_id: Optional[str] = None`
- **Description**: Run ID for the coarse pose estimation model
- **Required**: Must be set (cannot be `None`) before running evaluation
- **Usage**: Loads the coarse model that generates initial pose hypotheses
- **Example**: `"coarse-rcnn-416896-86400"`

##### `refiner_run_id: Optional[str] = None`
- **Description**: Run ID for the refiner model
- **Required**: Must be set (cannot be `None`) before running evaluation
- **Usage**: Loads the iterative refiner model that improves pose estimates
- **Example**: `"refiner-rcnn-416896-86400"`

#### Dataset Configuration

##### `ds_name: str = "ycbv.bop19"`
- **Description**: Name of the dataset to evaluate on
- **Format**: `{dataset_name}.{split}` (e.g., `"ycbv.bop19"`, `"lmo.bop19"`)
- **Supported Datasets**: 
  - BOP datasets: `lm`, `lmo`, `tless`, `tudl`, `icbin`, `itodd`, `hb`, `ycbv`
  - ModelNet datasets: `modelnet.{category}.test`
- **Note**: The `.bop19` suffix is required for BOP test datasets

#### Inference Configuration

##### `inference: InferenceConfig = InferenceConfig()`
- **Description**: Configuration object for inference parameters
- **Type**: `InferenceConfig` dataclass
- **Key Parameters** (see `InferenceConfig` below):
  - `detection_type`: `"detector"` or `"gt"`
  - `coarse_estimation_type`: `"SO3_grid"` or `"external"`
  - `SO3_grid_size`: Size of SO(3) rotation grid (default: 576)
  - `n_refiner_iterations`: Number of refiner iterations (default: 5)
  - `n_pose_hypotheses`: Number of pose hypotheses per detection (default: 5)
  - `run_depth_refiner`: Whether to run depth refinement (default: `False`)
  - `depth_refiner`: Type of depth refiner: `"icp"` or `"teaserpp"` (default: `None`)
  - `bsz_images`: Batch size for coarse model (default: 576)
  - `bsz_objects`: Batch size for refiner (default: 16)

#### Run Management

##### `result_id: Optional[str] = None`
- **Description**: Unique identifier for this evaluation run
- **Required**: Must be set before running evaluation
- **Usage**: Used to create the save directory: `RESULTS_DIR / result_id`
- **Example**: `"eval_v1"`, `"baseline_ycbv"`

##### `n_dataloader_workers: int = 8`
- **Description**: Number of worker processes for data loading
- **Usage**: Parallel data loading for faster evaluation
- **Recommendation**: Set based on CPU cores available

##### `n_rendering_workers: int = 8`
- **Description**: Number of worker processes for mesh database rendering
- **Usage**: Parallel rendering for mesh database creation
- **Recommendation**: Set based on CPU cores available

##### `n_frames: Optional[int] = None`
- **Description**: Limit evaluation to first N frames (for debugging/quick tests)
- **Default**: `None` (evaluate all frames)
- **Usage**: Useful for quick sanity checks or debugging
- **Example**: `n_frames=100` evaluates only the first 100 frames

##### `batch_size: int = 1`
- **Description**: Batch size for scene dataset loading
- **Note**: Currently must be 1 (single image per batch)
- **Usage**: Each batch contains one scene observation (image + detections)

##### `save_dir: Optional[str] = None`
- **Description**: Base directory for saving results
- **Default**: `None` (automatically set to `RESULTS_DIR / result_id`)
- **Structure**: Results are saved in `save_dir / ds_name / detection_type+coarse_estimation_type /`
- **Note**: Can be overridden for custom save locations

##### `bsz_images: int = 256`
- **Description**: Batch size for processing images through the coarse model
- **Usage**: How many images to process in parallel during coarse estimation
- **Note**: Different from `batch_size` (which is for dataset loading)
- **Recommendation**: Set based on GPU memory

##### `bsz_objects: int = 16`
- **Description**: Batch size for processing objects through the refiner
- **Usage**: How many object instances to refine in parallel
- **Recommendation**: Set based on GPU memory and number of objects per image

##### `skip_inference: bool = False`
- **Description**: Skip running inference (useful if predictions already exist)
- **Usage**: Set to `True` to only run BOP evaluation on existing results
- **Note**: Requires that `results.pth.tar` already exists in the save directory

##### `skip_evaluation: bool = True`
- **Description**: Skip computing evaluation metrics (ModelNet-specific)
- **Default**: `True` (metrics are typically computed via BOP evaluation)
- **Usage**: Set to `False` to compute ModelNet error metrics during inference

#### Hardware Configuration

##### `hardware: HardwareConfig = HardwareConfig()`
- **Description**: Hardware resource configuration
- **Type**: `HardwareConfig` dataclass
- **Parameters**:
  - `n_cpus: int = 8`: Number of CPU cores available
  - `n_gpus: int = 1`: Number of GPUs available
- **Usage**: Used for distributed evaluation and resource allocation

##### `global_batch_size: Optional[int] = None`
- **Description**: Global batch size across all GPUs (for distributed training/evaluation)
- **Default**: `None` (not used in current implementation)
- **Usage**: Advanced parameter for multi-GPU setups

#### Debug Configuration

##### `debug: bool = False`
- **Description**: Enable debug mode
- **Effects** when enabled:
  - Sets `batch_size = 1`
  - Sets `n_frames = 2 * batch_size * hardware.n_gpus` (very small subset)
  - Sets `save_dir = DEBUG_RESULTS_DIR / result_id`
- **Usage**: Quick testing and debugging

---

### Class: `FullEvalConfig`

Extends `EvalConfig` to support batch evaluation across multiple datasets and configurations.

#### Additional Parameters

##### `detection_coarse_types: Optional[List] = None`
- **Description**: List of (detection_type, coarse_estimation_type) tuples to evaluate
- **Format**: `List[Tuple[str, str]]`
- **Example**: `[("gt", "SO3_grid"), ("detector", "SO3_grid")]`
- **Required**: Must be set and non-empty
- **Usage**: Each combination is evaluated separately and saved in its own directory

##### `ds_names: Optional[List[str]] = None`
- **Description**: List of dataset names to evaluate on
- **Format**: `List[str]`
- **Example**: `["ycbv.bop19", "lmo.bop19", "tless.bop19"]`
- **Required**: Must be set
- **Special Value**: Can be set to `"BOP_TEST_DATASETS"` string, which resolves to all BOP test datasets

##### `run_bop_eval: bool = True`
- **Description**: Whether to run BOP evaluation after inference
- **Default**: `True`
- **Usage**: Set to `False` to skip BOP evaluation (only run inference)

##### `modelnet_categories: Optional[List[str]] = None`
- **Description**: List of ModelNet categories to evaluate (for ModelNet datasets)
- **Usage**: ModelNet-specific parameter

---

### Class: `HardwareConfig`

Configuration for hardware resources.

#### Parameters

##### `n_cpus: int = 8`
- **Description**: Number of CPU cores available
- **Usage**: Used for worker process allocation

##### `n_gpus: int = 1`
- **Description**: Number of GPUs available
- **Usage**: Used for distributed evaluation setup

---

### Class: `BOPEvalConfig`

Configuration for running BOP evaluation on existing results.

#### Parameters

##### `results_path: str`
- **Description**: Path to the results file (`results.pth.tar`)
- **Required**: Must be set
- **Format**: Full path to the results file

##### `dataset: str`
- **Description**: BOP dataset name (without `.bop19` suffix)
- **Example**: `"ycbv"`, `"lmo"`, `"tless"`
- **Required**: Must be set

##### `split: str`
- **Description**: Dataset split to evaluate
- **Default**: `"test"`
- **Usage**: Typically `"test"` for BOP evaluation

##### `eval_dir: str`
- **Description**: Directory where BOP evaluation results will be saved
- **Required**: Must be set
- **Structure**: BOP evaluation scripts save results in subdirectories here

##### `method: str`
- **Description**: Prediction method to evaluate
- **Required**: Must be set
- **Valid Values**: 
  - `"refiner/final"`: Final refiner predictions
  - `"depth_refiner"`: Depth-refined predictions
  - Other prediction keys from the results
- **Note**: The method name is sanitized (replacing `/` and `_` with `-`) for BOP CSV filename

##### `detection_method: Optional[str] = None`
- **Description**: Detection method name (for detection evaluation)
- **Default**: `None`
- **Usage**: Currently not fully implemented

##### `convert_only: bool = False`
- **Description**: Only convert results to BOP format, don't run evaluation
- **Default**: `False`
- **Usage**: Set to `True` to skip running BOP evaluation scripts
- **Note**: Automatically set to `True` for `hb` and `itodd` test splits

---

## Usage Examples

### Basic Single Dataset Evaluation

```python
from megapose.evaluation.eval_config import EvalConfig, HardwareConfig
from megapose.inference.types import InferenceConfig

# Create configuration
cfg = EvalConfig(
    detector_run_id="bop_pbr",
    coarse_run_id="coarse-rcnn-416896-86400",
    refiner_run_id="refiner-rcnn-416896-86400",
    ds_name="ycbv.bop19",
    result_id="my_eval_run",
    inference=InferenceConfig(
        detection_type="detector",
        coarse_estimation_type="SO3_grid",
        n_refiner_iterations=5,
        run_depth_refiner=True,
        depth_refiner="icp",
    ),
    hardware=HardwareConfig(n_cpus=16, n_gpus=1),
    batch_size=1,
    n_frames=None,  # Evaluate all frames
)

# Run evaluation
from megapose.evaluation.evaluation import run_eval
results = run_eval(cfg)
```

### Full Evaluation Across Multiple Datasets

```python
from megapose.evaluation.eval_config import FullEvalConfig, HardwareConfig
from megapose.inference.types import InferenceConfig

# Create full evaluation configuration
cfg = FullEvalConfig(
    detector_run_id="bop_pbr",
    coarse_run_id="coarse-rcnn-416896-86400",
    refiner_run_id="refiner-rcnn-416896-86400",
    result_id="full_eval",
    detection_coarse_types=[
        ("gt", "SO3_grid"),
        ("detector", "SO3_grid"),
    ],
    ds_names=["ycbv.bop19", "lmo.bop19", "tless.bop19"],
    inference=InferenceConfig(
        detection_type="detector",  # Will be overridden per combination
        coarse_estimation_type="SO3_grid",  # Will be overridden per combination
        n_refiner_iterations=5,
    ),
    run_bop_eval=True,
    hardware=HardwareConfig(n_cpus=16, n_gpus=4),
)

# Run full evaluation
from megapose.scripts.run_full_megapose_eval import run_full_eval
run_full_eval(cfg)
```

### Command-Line Usage

```bash
python -m megapose.scripts.run_full_megapose_eval \
    coarse_run_id=coarse-rcnn-416896-86400 \
    refiner_run_id=refiner-rcnn-416896-86400 \
    result_id=my_eval \
    detection_coarse_types=[["gt","SO3_grid"],["detector","SO3_grid"]] \
    ds_names=[ycbv.bop19,lmo.bop19] \
    inference.n_refiner_iterations=5 \
    inference.run_depth_refiner=true \
    inference.depth_refiner=icp \
    hardware.n_gpus=4
```

---

## Result Structure

### Predictions Format

Predictions are stored as `PandasTensorCollection` objects with:

**`infos` DataFrame** (columns):
- `label`: Object label (e.g., `"obj_000001"`)
- `scene_id`: Scene identifier
- `view_id`: Image/view identifier
- `instance_id`: Instance identifier (for multiple instances of same object)
- `pose_score`: Confidence score for the pose estimate
- `score`: Detection score (if from detector)
- `time`: Inference time (if recorded)

**`tensors` Dictionary**:
- `poses`: `[N, 4, 4]` float32 tensor of 4x4 transformation matrices (camera-to-object)

### Results Dictionary

The saved `results.pth.tar` contains:
- `predictions`: Dictionary mapping prediction keys to `PandasTensorCollection`
- `metrics`: Dictionary of evaluation metrics (if computed)
- `dfs`: Dictionary of error dataframes (if computed)
- `summary`: Summary statistics dictionary
- `summary_txt`: Human-readable summary string

---

## Notes and Best Practices

1. **Distributed Evaluation**: The evaluation automatically uses distributed mode if multiple GPUs are available. Ensure proper distributed setup (e.g., `torch.distributed.init_process_group`).

2. **Memory Management**: Adjust `bsz_images` and `bsz_objects` based on GPU memory. Larger batches are faster but require more memory.

3. **Result Organization**: Results are organized by dataset and detection/coarse combination. This makes it easy to compare different methods.

4. **BOP Evaluation**: BOP evaluation requires the BOP toolkit to be installed and configured. Results are automatically converted to BOP format.

5. **Debug Mode**: Use `debug=True` for quick testing. It evaluates only a few frames and saves to a debug directory.

6. **Skipping Inference**: If you only want to run BOP evaluation on existing results, set `skip_inference=True` and ensure results exist.

7. **Ground Truth Detections**: Using `detection_type="gt"` is useful for evaluating pose estimation quality independently of detection quality.


