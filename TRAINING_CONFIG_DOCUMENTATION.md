# TrainingConfig Parameter Documentation

This document provides detailed explanations of all parameters in the `TrainingConfig` class, with references to where they are used in the codebase.

## Dataset Parameters

### `train_datasets: List[DatasetConfig]`
- **Default**: `[]` (empty list)
- **Type**: List of `DatasetConfig` objects
- **Description**: List of datasets to use for training. Each `DatasetConfig` contains:
  - `ds_name`: Name of the scene dataset
  - `mesh_obj_ds_name`: Name of the mesh object dataset
  - `renderer_obj_ds_name`: Name of the renderer-compatible object dataset
  - `n_repeats`: Number of times to repeat this dataset (default: 1)
- **Usage**: 
  - Used in `train_megapose.py:118` to create renderer and mesh object datasets
  - Used in `train_megapose.py:156` to create the training scene dataset iterator
- **Code Reference**: `training/train_megapose.py:118-119, 156`

### `input_resize: Resolution`
- **Default**: `(540, 720)`
- **Type**: Tuple of (height, width)
- **Description**: Resolution to resize input images to during training. Images are resized to this resolution before being fed to the network.
- **Usage**: 
  - Passed to `PoseDataset` constructor in `train_megapose.py:161`
  - Used for both training and validation datasets
- **Code Reference**: `training/train_megapose.py:161, 186`

### `val_datasets: List[DatasetConfig]`
- **Default**: `[]` (empty list)
- **Type**: List of `DatasetConfig` objects
- **Description**: List of datasets to use for validation. Same structure as `train_datasets`.
- **Usage**: 
  - Used in `train_megapose.py:118` to create object datasets
  - Used in `train_megapose.py:183` to create validation scene dataset (deterministic)
- **Code Reference**: `training/train_megapose.py:118, 183`

### `val_epoch_interval: int`
- **Default**: `10`
- **Description**: Run validation every N epochs. Validation is also always run on epoch 1.
- **Usage**: 
  - Checked in `train_megapose.py:374` to determine if validation should run: `epoch % cfg.val_epoch_interval == 0 or epoch == 1`
- **Code Reference**: `training/train_megapose.py:374`

### `split_objects_across_gpus: bool`
- **Default**: `True`
- **Description**: If True, objects are split across GPUs in distributed training. Each GPU only processes a subset of objects.
- **Usage**: 
  - Used in `train_megapose.py:96` to decide whether to split objects across GPUs
  - If True, objects are randomly permuted and split across ranks
  - If False, all GPUs process all objects
- **Code Reference**: `training/train_megapose.py:94-112`

### `n_max_objects: Optional[int]`
- **Default**: `None`
- **Description**: Maximum number of objects to use for training (useful for debugging). If None, all objects are used.
- **Usage**: 
  - Used in `train_megapose.py:106-107` to limit the number of objects per GPU
  - If set, only the first N objects after splitting are kept
- **Code Reference**: `training/train_megapose.py:106-107`

## Mesh Parameters

### `n_symmetries_batch: int`
- **Default**: `32`
- **Description**: Number of symmetry transformations to batch together when processing symmetric objects. Higher values use more memory but can be faster.
- **Usage**: 
  - Passed to `mesh_db.batched()` in `train_megapose.py:212`
  - Used when creating the batched mesh database from object datasets
- **Code Reference**: `training/train_megapose.py:212`, `lib3d/rigid_mesh_database.py:90`

### `resample_n_points: Optional[int]`
- **Default**: `None`
- **Description**: If set, resample mesh points to this number. Useful for normalizing point clouds from different meshes. If None, uses original mesh vertices.
- **Usage**: 
  - Passed to `mesh_db.batched()` in `train_megapose.py:212`
  - Used in `lib3d/rigid_mesh_database.py:99-108` to resample points from meshes
- **Code Reference**: `training/train_megapose.py:212`, `lib3d/rigid_mesh_database.py:99-108`

## Data Augmentation Parameters

### `rgb_augmentation: bool`
- **Default**: `True`
- **Description**: Enable RGB image augmentation (color jitter, brightness, contrast, etc.) during training.
- **Usage**: 
  - Passed to `PoseDataset` constructor as `apply_rgb_augmentation` in `train_megapose.py:162`
  - Only applied during training, disabled for validation
- **Code Reference**: `training/train_megapose.py:162, 187`

### `background_augmentation: bool`
- **Default**: `True`
- **Description**: Enable background augmentation (replace background with random images) during training.
- **Usage**: 
  - Passed to `PoseDataset` constructor as `apply_background_augmentation` in `train_megapose.py:163`
  - Only applied during training, disabled for validation
- **Code Reference**: `training/train_megapose.py:163, 189`

### `depth_augmentation: bool`
- **Default**: `False`
- **Description**: Enable depth augmentation (noise, blur, dropout, etc.) during training.
- **Usage**: 
  - Passed to `PoseDataset` constructor as `apply_depth_augmentation` in `train_megapose.py:164`
  - Only applied during training, disabled for validation
- **Code Reference**: `training/train_megapose.py:164, 188`

### `depth_augmentation_level: int`
- **Default**: `2`
- **Description**: Intensity level of depth augmentation. Higher values apply more aggressive augmentation.
- **Usage**: 
  - Passed to `PoseDataset` constructor in `train_megapose.py:166`
  - Controls the strength of depth augmentation transforms
- **Code Reference**: `training/train_megapose.py:166`

### `min_area: Optional[float]`
- **Default**: `None`
- **Description**: Minimum 2D bounding box area (in pixels) for an object to be included in training. Objects with smaller visible areas are filtered out.
- **Usage**: 
  - Passed to `PoseDataset` constructor in `train_megapose.py:165, 190`
  - Used in `datasets/pose_dataset.py:286-292` to filter objects based on bbox area
- **Code Reference**: `training/train_megapose.py:165, 190`, `datasets/pose_dataset.py:286-292`

## Run Management Parameters

### `run_id: Optional[str]`
- **Default**: `None`
- **Description**: Unique identifier for this training run. If None, will be generated from `config_id`, `run_comment`, and `run_postfix`.
- **Usage**: 
  - Used to create the save directory: `EXP_DIR / cfg.run_id` in `run_megapose_training.py:360`
  - Must be set before training starts (asserted in `run_megapose_training.py:358`)
- **Code Reference**: `scripts/run_megapose_training.py:288-290, 358-360`

### `resume_run_id: Optional[str]`
- **Default**: `None`
- **Description**: ID of a previous run to resume training from. Loads checkpoint and continues from that epoch.
- **Usage**: 
  - Used in `train_megapose.py:225-238` to load checkpoint and set starting epoch
  - Loads from `EXP_DIR / resume_run_id / checkpoint.pth.tar`
- **Code Reference**: `training/train_megapose.py:225-238`

### `run_id_pretrain: Optional[str]`
- **Default**: `None`
- **Description**: ID of a pretrained model to load weights from before training starts.
- **Usage**: 
  - Used in `train_megapose.py:219-223` to load pretrained weights
  - Loads from `EXP_DIR / run_id_pretrain / checkpoint.pth.tar`
- **Code Reference**: `training/train_megapose.py:219-223`

### `save_dir: Optional[str]`
- **Default**: `None`
- **Description**: Directory where checkpoints and logs are saved. If None, set to `EXP_DIR / run_id`.
- **Usage**: 
  - Set in `run_megapose_training.py:360` if not provided
  - Used in `training/utils.py:150` to create save directory and save checkpoints
- **Code Reference**: `scripts/run_megapose_training.py:360`, `training/utils.py:150`

### `run_comment: str`
- **Default**: `""`
- **Description**: Optional comment string to include in the generated run_id.
- **Usage**: 
  - Used in `run_megapose_training.py:290` when generating run_id: `f"{config_id}-{cfg.run_comment}-{cfg.run_postfix}"`
- **Code Reference**: `scripts/run_megapose_training.py:290`

### `run_postfix: str`
- **Default**: Random 6-digit integer
- **Description**: Random postfix added to run_id to ensure uniqueness.
- **Usage**: 
  - Used in `run_megapose_training.py:289-290` when generating run_id
  - Defaults to `str(np.random.randint(int(1e6)))`
- **Code Reference**: `scripts/run_megapose_training.py:289-290`, `training/training_config.py:80`

### `batch_size: int`
- **Default**: `16`
- **Description**: Batch size per GPU. Global batch size = `batch_size * n_gpus`.
- **Usage**: 
  - Used in DataLoader creation in `train_megapose.py:172, 195`
  - Used to calculate batches per epoch: `epoch_size // batch_size` in `train_megapose.py:253`
  - Global batch size calculated in `train_megapose.py:91`
- **Code Reference**: `training/train_megapose.py:91, 172, 195, 253`

### `epoch_size: int`
- **Default**: `115200`
- **Description**: Number of samples per epoch (global across all GPUs). Each GPU processes `epoch_size // n_gpus` samples.
- **Usage**: 
  - Used to calculate batches per epoch in `train_megapose.py:252-253`
  - Each rank processes `epoch_size // world_size` samples
- **Code Reference**: `training/train_megapose.py:252-253`

### `val_size: int`
- **Default**: `1280`
- **Description**: Number of validation samples to process (global across all GPUs).
- **Usage**: 
  - Used in `train_megapose.py:361` to calculate number of validation batches: `(cfg.val_size // get_world_size()) // cfg.batch_size`
- **Code Reference**: `training/train_megapose.py:361`

### `n_epochs: int`
- **Default**: `700`
- **Description**: Total number of training epochs.
- **Usage**: 
  - Used as upper bound in training loop: `range(start_epoch, cfg.n_epochs + 1)` in `train_megapose.py:268`
- **Code Reference**: `training/train_megapose.py:268`

### `save_epoch_interval: int`
- **Default**: `100`
- **Description**: Save a numbered checkpoint every N epochs (in addition to the latest checkpoint which is always saved).
- **Usage**: 
  - Used in `training/utils.py:171` to save epoch-specific checkpoints: `if cfg.save_epoch_interval is not None and epoch % cfg.save_epoch_interval == 0`
- **Code Reference**: `training/utils.py:171-172`

### `n_dataloader_workers: int`
- **Default**: `8`
- **Description**: Number of worker processes for data loading.
- **Usage**: 
  - Passed to DataLoader as `num_workers` in `train_megapose.py:173, 196`
- **Code Reference**: `training/train_megapose.py:173, 196`

### `n_rendering_workers: int`
- **Default**: `8`
- **Description**: Number of worker processes for rendering.
- **Usage**: 
  - Passed to `Panda3dBatchRenderer` constructor as `n_workers` in `train_megapose.py:205`
- **Code Reference**: `training/train_megapose.py:205`

### `sample_buffer_size: int`
- **Default**: `200`
- **Description**: Buffer size for webdataset sampling. Larger buffers provide more random sampling but use more memory.
- **Usage**: 
  - Passed to `IterableWebSceneDataset` constructor as `buffer_size` in `train_megapose.py:145`
  - Only used for WebSceneDataset types
- **Code Reference**: `training/train_megapose.py:145`

### `renderer: str`
- **Default**: `"panda3d"`
- **Description**: Renderer backend to use. Currently only "panda3d" is supported.
- **Usage**: 
  - Checked in `training/pose_models_cfg.py:84-86` for backward compatibility
  - Used to create `Panda3dBatchRenderer` in `train_megapose.py:203`
- **Code Reference**: `training/pose_models_cfg.py:84-86`, `training/train_megapose.py:203`

### `logging_style: str`
- **Default**: `"manyprints"`
- **Description**: Logging style. Options: "manyprints" (print statements) or "tqdm" (progress bars).
- **Usage**: 
  - Used in `train_megapose.py:286` to disable tqdm progress bar: `disable=cfg.logging_style != "tqdm"`
- **Code Reference**: `training/train_megapose.py:286`

## Network Architecture Parameters

### `backbone_str: str`
- **Default**: `"vanilla_resnet34"`
- **Description**: Backbone architecture. Options: "vanilla_resnet34", "resnet34", "resnet18", or "resnet34_width=X" for custom width.
- **Usage**: 
  - Used in `training/pose_models_cfg.py:104-118` to create the backbone network
  - Determines the feature extractor architecture
- **Code Reference**: `training/pose_models_cfg.py:104-118`

### `multiview_type: str`
- **Default**: `"TCO"`
- **Description**: Type of multiview rendering. Options include:
  - `"TCO"`: Single view from object to camera
  - `"TCO+front_1view"`: TCO + 1 front view
  - `"TCO+front_3views"`: TCO + 3 front views
  - `"1view_TCO"`: Single view (for coarse models)
- **Usage**: 
  - Passed to `PosePredictor` constructor in `training/pose_models_cfg.py:129`
  - Used to determine which views to render
- **Code Reference**: `training/pose_models_cfg.py:129`

### `views_inplane_rotations: bool`
- **Default**: `False`
- **Description**: Whether to apply in-plane rotations to rendered views for data augmentation.
- **Usage**: 
  - Passed to `PosePredictor` constructor in `training/pose_models_cfg.py:128`
  - Used in multiview generation
- **Code Reference**: `training/pose_models_cfg.py:128`

### `n_rendered_views: int`
- **Default**: `1`
- **Description**: Number of rendered views to generate and use as input to the network.
- **Usage**: 
  - Used in `training/pose_models_cfg.py:102` to calculate input channels: `(n_channels + n_normals_channels + n_rendered_depth_channels) * cfg.n_rendered_views`
  - Passed to `PosePredictor` constructor in `training/pose_models_cfg.py:127`
- **Code Reference**: `training/pose_models_cfg.py:102, 127`

### `remove_TCO_rendering: bool`
- **Default**: `False`
- **Description**: If True, removes the TCO (object-to-camera) rendering, only using additional views. Used for coarse models.
- **Usage**: 
  - Passed to `PosePredictor` constructor in `training/pose_models_cfg.py:134`
  - Used in coarse model configuration (see `make_coarse_cfg` in `run_megapose_training.py:157`)
- **Code Reference**: `training/pose_models_cfg.py:134`, `scripts/run_megapose_training.py:157`

### `predict_rendered_views_logits: bool`
- **Default**: `False`
- **Description**: If True, the network predicts confidence logits for each rendered view (used for coarse pose estimation).
- **Usage**: 
  - Passed to `PosePredictor` constructor in `training/pose_models_cfg.py:133`
  - Used in coarse models to classify which view is correct
  - Required for `hypotheses_init_method == "coarse_classif_multiview_paper"`
- **Code Reference**: `training/pose_models_cfg.py:133`, `training/megapose_forward_loss.py:100-101, 209-220`

### `predict_pose_update: bool`
- **Default**: `True`
- **Description**: If True, the network predicts pose updates (refinement). If False, only predicts view logits (coarse estimation).
- **Usage**: 
  - Passed to `PosePredictor` constructor in `training/pose_models_cfg.py:135`
  - Used in loss calculation: if True, pose loss is computed in `training/megapose_forward_loss.py:167-178, 203-207`
  - Set to False for coarse models
- **Code Reference**: `training/pose_models_cfg.py:135`, `training/megapose_forward_loss.py:167-178, 203-207`

### `render_normals: bool`
- **Default**: `True`
- **Description**: If True, renders surface normals in addition to RGB. Increases input channels by 3.
- **Usage**: 
  - Used in `training/pose_models_cfg.py:96` to calculate input channels: `n_normals_channels = 3 if cfg.render_normals else 0`
  - Passed to `PosePredictor` constructor in `training/pose_models_cfg.py:130`
- **Code Reference**: `training/pose_models_cfg.py:96, 130`

### `input_depth: bool`
- **Default**: `False`
- **Description**: If True, uses depth images as input (RGB-D instead of RGB). Increases input channels by 1.
- **Usage**: 
  - Used in `training/pose_models_cfg.py:98` to calculate input channels: `n_depth_channels = 1 if cfg.input_depth else 0`
  - Passed to `PosePredictor` constructor in `training/pose_models_cfg.py:132`
  - Used in `train_megapose.py:140` to load depth from datasets
- **Code Reference**: `training/pose_models_cfg.py:98, 132`, `training/train_megapose.py:140`

### `depth_normalization_type: str`
- **Default**: `"tCR_scale_clamp_center"`
- **Description**: Type of depth normalization to apply. Options include depth scaling and clamping strategies.
- **Usage**: 
  - Passed to `PosePredictor` constructor in `training/pose_models_cfg.py:136`
  - Used in depth processing within the model
- **Code Reference**: `training/pose_models_cfg.py:136`

### `render_depth: bool`
- **Default**: `False`
- **Description**: If True, renders depth maps in addition to RGB. Increases rendered view channels by 1.
- **Usage**: 
  - Used in `training/pose_models_cfg.py:97` to calculate input channels: `n_rendered_depth_channels = 1 if cfg.render_depth else 0`
  - Passed to `PosePredictor` constructor in `training/pose_models_cfg.py:131`
  - Typically used together with `input_depth=True`
- **Code Reference**: `training/pose_models_cfg.py:97, 131`

## Training Parameters - Hypotheses

### `hypotheses_init_method: str`
- **Default**: `"refiner_gt+noise"`
- **Description**: Method to initialize pose hypotheses. Options:
  - `"refiner_gt+noise"`: Start from ground truth pose + noise (for refiner training)
  - `"coarse_classif_multiview_paper"`: Initialize from multiple candidate views (for coarse model)
  - `"coarse_z_up+auto-depth"`: Initialize from bounding box with z-up assumption
- **Usage**: 
  - Used in `training/megapose_forward_loss.py:81-140` to determine how to initialize hypotheses
  - Different methods used for refiner vs coarse models
- **Code Reference**: `training/megapose_forward_loss.py:81-140`

### `n_hypotheses: int`
- **Default**: `1`
- **Description**: Number of pose hypotheses to process per image. For refiner: typically 1. For coarse: typically 6.
- **Usage**: 
  - Used throughout `training/megapose_forward_loss.py` to create multiple hypotheses
  - Affects batch size: `hypotheses_image_ids` has shape `(batch_size, n_hypotheses)`
- **Code Reference**: `training/megapose_forward_loss.py:71, 75-79, 200-202`

### `init_euler_deg_std: Tuple[float, float, float]`
- **Default**: `(15, 15, 15)`
- **Description**: Standard deviation (in degrees) for adding noise to Euler angles (roll, pitch, yaw) when initializing hypotheses.
- **Usage**: 
  - Used in `training/megapose_forward_loss.py:94-95, 105` when adding noise to poses
  - Passed to `add_noise` function
- **Code Reference**: `training/megapose_forward_loss.py:94-95, 105`

### `init_trans_std: Tuple[float, float, float]`
- **Default**: `(0.01, 0.01, 0.05)`
- **Description**: Standard deviation (in meters) for adding noise to translation (x, y, z) when initializing hypotheses. Z-axis typically has larger noise.
- **Usage**: 
  - Used in `training/megapose_forward_loss.py:95, 106` when adding noise to poses
  - Passed to `add_noise` function
- **Code Reference**: `training/megapose_forward_loss.py:95, 106`

## Optimizer Parameters

### `optimizer: str`
- **Default**: `"adam"`
- **Description**: Optimizer type. Options: "adam" or "sgd".
- **Usage**: 
  - Used in `training/utils.py:116-124` to create the optimizer
  - If "sgd", also requires `sgd_momentum` parameter
- **Code Reference**: `training/utils.py:116-124`

### `weight_decay: float`
- **Default**: `0.0`
- **Description**: L2 weight decay (regularization) coefficient.
- **Usage**: 
  - Passed to optimizer constructor in `training/utils.py:118, 121`
- **Code Reference**: `training/utils.py:118, 121`

### `clip_grad_norm: float`
- **Default**: `1000.0`
- **Description**: Maximum gradient norm for gradient clipping. Gradients are clipped to this value to prevent explosion.
- **Usage**: 
  - Used in `training/train_megapose.py:315-317` to clip gradients: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.clip_grad_norm, norm_type=2)`
- **Code Reference**: `training/train_megapose.py:315-317`

### `lr: float`
- **Default**: `3e-4`
- **Description**: Initial learning rate.
- **Usage**: 
  - Passed to optimizer constructor in `training/utils.py:118, 121`
  - Modified by learning rate schedule during training
- **Code Reference**: `training/utils.py:118, 121`

### `n_epochs_warmup: int`
- **Default**: `50`
- **Description**: Number of epochs for learning rate warmup. Learning rate linearly increases from 0 to `lr` during warmup.
- **Usage**: 
  - Used in `training/utils.py:135-139` to calculate warmup learning rate ratio
  - If 0, no warmup is applied
- **Code Reference**: `training/utils.py:135-139`

### `lr_epoch_decay: int`
- **Default**: `500`
- **Description**: Learning rate is divided by 10 every N epochs after warmup.
- **Usage**: 
  - Used in `training/utils.py:141` to decay learning rate: `lr_ratio /= 10 ** (epoch_id // cfg.lr_epoch_decay)`
- **Code Reference**: `training/utils.py:141`

## Miscellaneous Training Parameters

### `n_iterations: int`
- **Default**: `3`
- **Description**: Number of refinement iterations. The network refines the pose iteratively this many times.
- **Usage**: 
  - Used in `training/train_megapose.py:273-275` to determine iterations (can be increased during training)
  - Passed to model forward pass in `training/megapose_forward_loss.py:148`
  - Used in loss calculation loop in `training/megapose_forward_loss.py:163`
- **Code Reference**: `training/train_megapose.py:273-275`, `training/megapose_forward_loss.py:148, 163`

### `add_iteration_epoch_interval: int`
- **Default**: `100`
- **Description**: Every N epochs, increase the number of iterations by 1 (up to `n_iterations`). Used for curriculum learning.
- **Usage**: 
  - Used in `training/train_megapose.py:272-275` to gradually increase iterations: `n_iterations = min(epoch // cfg.add_iteration_epoch_interval + 1, cfg.n_iterations)`
  - If None, always uses `n_iterations`
- **Code Reference**: `training/train_megapose.py:272-275`

### `random_ambient_light: bool`
- **Default**: `True`
- **Description**: If True, randomizes ambient light parameters during rendering for data augmentation.
- **Usage**: 
  - Passed to model forward pass in `training/megapose_forward_loss.py:149`
  - Used in `models/pose_rigid.py:362` to randomize lighting
- **Code Reference**: `training/megapose_forward_loss.py:149`, `models/pose_rigid.py:362`

## Loss Parameters

### `n_points_loss: int`
- **Default**: `2000`
- **Description**: Number of 3D points to sample from the mesh for computing the pose loss.
- **Usage**: 
  - Used in `training/megapose_forward_loss.py:153` to sample points: `meshes.sample_points(cfg.n_points_loss)`
  - More points = more accurate loss but slower computation
- **Code Reference**: `training/megapose_forward_loss.py:153`

### `loss_alpha_pose: float`
- **Default**: `1.0`
- **Description**: Weight for the pose loss term. Higher values increase the importance of pose accuracy.
- **Usage**: 
  - Used in `training/megapose_forward_loss.py:205` to weight pose loss: `loss_hypotheses += cfg.loss_alpha_pose * losses_pose`
  - Only used if `predict_pose_update=True`
- **Code Reference**: `training/megapose_forward_loss.py:205`

### `renderings_logits_temperature: float`
- **Default**: `1.0`
- **Description**: Temperature parameter for softmax over rendered view logits. Higher values = softer distribution.
- **Usage**: 
  - Used in `training/megapose_forward_loss.py:214` to scale logits: `rendering_logits /= cfg.renderings_logits_temperature`
  - Only used if `predict_rendered_views_logits=True`
- **Code Reference**: `training/megapose_forward_loss.py:214`

### `loss_alpha_renderings_confidence: float`
- **Default**: `0.0`
- **Description**: Weight for the rendered views confidence loss (classification loss). Used for coarse models.
- **Usage**: 
  - Used in `training/megapose_forward_loss.py:220` to weight confidence loss: `loss_hypotheses += cfg.loss_alpha_renderings_confidence * loss_renderings_confidence`
  - Only used if `predict_rendered_views_logits=True`
  - Set to 1.0 for coarse models
- **Code Reference**: `training/megapose_forward_loss.py:220`

## Visualization Parameters

### `do_visualization: bool`
- **Default**: `False`
- **Description**: Whether to generate visualization outputs during training.
- **Usage**: 
  - Passed to `megapose_forward_loss` as `make_visualization` parameter
  - When True, creates Bokeh plots showing rendered views and predictions
- **Code Reference**: `training/megapose_forward_loss.py:226-324`

### `vis_epoch_interval: int`
- **Default**: `100`
- **Description**: Generate visualizations every N epochs.
- **Usage**: 
  - Can be checked to determine when to enable visualization (implementation may vary)
- **Code Reference**: `training/training_config.py:133`

### `vis_batch_size: int`
- **Default**: `64`
- **Description**: Number of samples to visualize per epoch (limited to avoid memory issues).
- **Usage**: 
  - Used in `training/megapose_forward_loss.py:271` to limit visualization: `for batch_idx in range(min(cfg.vis_batch_size, batch_size))`
- **Code Reference**: `training/megapose_forward_loss.py:271`

### `vis_save_only_last: bool`
- **Default**: `False`
- **Description**: If True, only save the latest visualization (overwrite previous). If False, save all visualizations with epoch numbers.
- **Usage**: 
  - Used in `training/utils.py:179` to determine visualization file naming
- **Code Reference**: `training/utils.py:179-182`

## Miscellaneous Parameters

### `pytorch_version: str`
- **Default**: Current PyTorch version
- **Description**: PyTorch version string (for logging/reproducibility).
- **Usage**: 
  - Automatically set to `torch.__version__` in `training/training_config.py:138`
  - Saved in config for reproducibility
- **Code Reference**: `training/training_config.py:138`

### `sync_batchnorm: bool`
- **Default**: `False`
- **Description**: If True, uses synchronized batch normalization across GPUs (required for small batch sizes per GPU).
- **Usage**: 
  - Used in `training/train_megapose.py:243-244` to convert BatchNorm to SyncBatchNorm: `torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)`
  - Typically enabled when using depth input
- **Code Reference**: `training/train_megapose.py:243-244`

### `overfit: bool`
- **Default**: `False`
- **Description**: If True, disables augmentation and uses very small dataset (for debugging overfitting).
- **Usage**: 
  - Used in `scripts/run_megapose_training.py:309-315` to modify config for overfitting experiments
- **Code Reference**: `scripts/run_megapose_training.py:309-315`

### `cuda_timing: bool`
- **Default**: `False`
- **Description**: If True, enables CUDA timing for profiling forward/backward pass times.
- **Usage**: 
  - Used in `training/train_megapose.py:297, 311` to enable/disable `CudaTimer`
  - When enabled, measures GPU timing more accurately
- **Code Reference**: `training/train_megapose.py:297, 311`

## Info Parameters

### `global_batch_size: Optional[int]`
- **Default**: `None`
- **Description**: Global batch size across all GPUs. Automatically set to `batch_size * n_gpus` if None.
- **Usage**: 
  - Calculated in `training/train_megapose.py:91`: `cfg.global_batch_size = world_size * cfg.batch_size`
  - Used for logging and tracking
- **Code Reference**: `training/train_megapose.py:91`

### `hardware: HardwareConfig`
- **Default**: `HardwareConfig(n_cpus=8, n_gpus=1)`
- **Description**: Hardware configuration specifying number of CPUs and GPUs.
- **Usage**: 
  - Set from environment variables in `scripts/run_megapose_training.py:325-328`
  - Used to verify GPU count matches distributed setup: `assert cfg.hardware.n_gpus == world_size` in `training/train_megapose.py:92`
- **Code Reference**: `scripts/run_megapose_training.py:325-328`, `training/train_megapose.py:92`

## Summary

The `TrainingConfig` class contains all hyperparameters and settings for training MegaPose models. It is organized into logical groups:
- **Dataset**: Data sources and loading configuration
- **Mesh**: Mesh processing and symmetry handling
- **Data Augmentation**: Augmentation strategies
- **Run Management**: Experiment tracking and checkpointing
- **Network**: Architecture and input/output configuration
- **Training**: Hypotheses, optimizer, and training loop settings
- **Loss**: Loss function weights and parameters
- **Visualization**: Visualization and debugging options

Most parameters have sensible defaults, but key parameters like `train_datasets`, `run_id`, and model-specific settings (refiner vs coarse) should be configured based on your use case.

