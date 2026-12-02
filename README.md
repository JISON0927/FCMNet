FCMNet
======

FCMNet is a semantic segmentation model for remote sensing imagery. It combines a ResNet-50 encoder, frequency-aware CEM and CCM decoder modules, and a gated flow transport head. The repository supports Vaihingen, Potsdam, and LoveDA.

Quick start
-----------

Run all commands from the project root. After installing dependencies and preparing a dataset as described below, train and evaluate with:

```bash
python train.py -c configs/vaihingen/fcmnet.json --data_root data/vaihingen --exp_name work_dirs/vaihingen
python test.py -c configs/vaihingen/fcmnet.json --data_root data/vaihingen --ckpt work_dirs/vaihingen/BEST_CHECKPOINT.ckpt --tta d4
```

Replace `BEST_CHECKPOINT.ckpt` with the actual best-checkpoint filename printed at the end of training. The dataset and model settings used for evaluation must match those used for training.

Installation
------------

Install PyTorch and torchvision compatible with the NVIDIA driver and CUDA toolkit on Linux. Install the remaining dependencies from the project root. See the [Mamba installation guide](https://github.com/state-spaces/mamba#installation) for CUDA build requirements.

```bash
python -m pip install setuptools wheel packaging ninja
MAMBA_KEEP_CUDA_BUILD=TRUE python -m pip install --no-build-isolation -r requirements.txt
python train.py --help
```

The requirements file lists the Python packages. PyTorch and torchvision must be installed first with versions that match the local CUDA environment. The default model requires `mamba-ssm`; its CUDA installation depends on the local compiler and PyTorch/CUDA combination. Default backbone weights are obtained through timm and may require network access.

Project structure
-----------------

```text
FCMNet/
  configs/
    vaihingen/fcmnet.json
    potsdam/fcmnet.json
    loveda/fcmnet.json
  fcmnet/
    data/
    models/
    losses.py
    optim.py
    training.py
    inference.py
    evaluate.py
  tools/
    preprocess.py
  train.py
  test.py
  online_test.py
```

Configuration files contain a dataset preset and data path. Further model and training options are defined in `fcmnet/config.py`. To select a different path, pass `--data_root`. Set configuration options with `--override KEY=VALUE`.

Data preparation
----------------

Vaihingen and Potsdam use the fixed image-level split from the reference rssegmentation project. Training patches use complete labels, size 1024 and stride 512. Test patches use eroded labels, size 1024 and stride 1024. Complete test labels are saved separately. The Vaihingen training images also produce horizontal and vertical flips. The reference project's additional random car-focused augmentation is not generated.

The fixed image identifiers are in `tools/preprocess.py`. The tool reports missing source IDs. It requires matching image and mask dimensions and creates data under an empty output directory.

Input image and mask directories must contain TIFF files whose names include the corresponding source IDs. Existing nonempty `train` or `test` output directories cause the tool to stop. Use a fresh output root for another run. Missing expected source images are reported, while selected images without matching masks cause an error.

```bash
python tools/preprocess.py --dataset vaihingen --image-dir data/vaihingen/ISPRS_semantic_labeling_Vaihingen/top --mask-dir data/vaihingen/ISPRS_semantic_labeling_Vaihingen_ground_truth_COMPLETE --eroded-mask-dir data/vaihingen/ISPRS_semantic_labeling_Vaihingen_ground_truth_eroded_COMPLETE --output-root data/vaihingen
python tools/preprocess.py --dataset potsdam --image-dir data/potsdam/2_Ortho_RGB --mask-dir data/potsdam/5_Labels_all --eroded-mask-dir data/potsdam/5_Labels_all_noBoundary --output-root data/potsdam
```

The processed ISPRS layout is shown below. Files are paired by filename stem.

```text
data/vaihingen/
  train/images_1024/
  train/masks_1024/
  test/images_1024/
  test/masks_1024/
  test/masks_1024_RGB/
```

The original LoveDA directories are used directly.

```text
data/LoveDA/
  Train/Urban/images_png/
  Train/Urban/masks_png/
  Train/Rural/images_png/
  Train/Rural/masks_png/
  Val/Urban/images_png/
  Val/Urban/masks_png/
  Val/Rural/images_png/
  Val/Rural/masks_png/
  Test/Urban/images_png/
  Test/Rural/images_png/
```

Training uses ISPRS `train` or LoveDA `Train`. Model selection uses ISPRS `test` or LoveDA `Val`. ISPRS test labels therefore participate in checkpoint selection. LoveDA `Test` is unlabeled and is used for prediction export.

ISPRS masks use the RGB class colors expected by the original implementation. Unrecognized colors, including black eroded boundaries, are ignored. LoveDA masks contain labels 0 through 7, where 0 is ignored and labels 1 through 7 are mapped internally to classes 0 through 6.

Training
--------

```bash
python train.py -c configs/vaihingen/fcmnet.json --seed 128 --exp_name work_dirs/vaihingen
python train.py -c configs/potsdam/fcmnet.json --seed 128 --exp_name work_dirs/potsdam
python train.py -c configs/loveda/fcmnet.json --seed 128 --exp_name work_dirs/loveda
```

The default backbone loads pretrained weights through timm. Pass `--backbone_pretrained weights/resnet50.pth` for local weights, or `--override backbone_timm_pretrained=False` to train from scratch. Resume using `--resume_ckpt path/to/last.ckpt` with the same configuration.

The default training configuration uses GPU index 0, a batch size of 4, crop size 512, and 8 data-loader workers. The Vaihingen and Potsdam presets run for 100 epochs and the LoveDA preset runs for 50 epochs. Change individual settings from the command line:

```bash
python train.py -c configs/vaihingen/fcmnet.json --data_root /path/to/vaihingen --epoch 50 --override train_batch_size=2 --override num_workers=4 --exp_name work_dirs/vaihingen
```

`--override` may be repeated. Configuration values are applied in this order: project defaults, dataset preset, JSON file, dedicated command-line options, then `--override`. Experiment name, resume checkpoint, and training seed are set by their dedicated command-line options.

Training writes the best checkpoint selected by validation mIoU and `last.ckpt` under the experiment directory. It also writes `train_metric.txt` and TensorBoard event files under that experiment name. To resume:

```bash
python train.py -c configs/vaihingen/fcmnet.json --data_root data/vaihingen --exp_name work_dirs/vaihingen --resume_ckpt work_dirs/vaihingen/last.ckpt
```

Evaluation
----------

```bash
python test.py -c configs/vaihingen/fcmnet.json --ckpt path/to/best.ckpt --tta d4
python test.py -c configs/potsdam/fcmnet.json --ckpt path/to/best.ckpt --tta d4
python test.py -c configs/loveda/fcmnet.json --ckpt path/to/best.ckpt --tta d4
python online_test.py -c configs/loveda/fcmnet.json --ckpt path/to/best.ckpt --tta d4 --masks_output_dir work_dirs/loveda/online_figs
```

The LoveDA online command reads unlabeled `Test` images and saves grayscale PNGs with model class indices 0 to 6 in separate `Urban` and `Rural` directories. The labeled LoveDA `Val` directory is used by `test.py`. The output indices follow the reference implementation. Check the current submission requirements before uploading predictions.

Inference modes are `none`, `d4`, `ms_tta`, and `sliding`. `--weights auto` selects online or EMA weights using checkpoint metadata. To evaluate ISPRS complete masks, add `--override test_mask_dir=data/vaihingen/test/masks_1024_RGB`. For color prediction images, add `--override save_preds=True --masks_output_dir work_dirs/predictions`.

The default inference mode is `d4`. Use `--tta none` for a single forward pass. Evaluation writes `eval_metric.txt` in the experiment directory. Pass `--metrics_json work_dirs/vaihingen/test.json` to save metrics as JSON. For example:

```bash
python test.py -c configs/vaihingen/fcmnet.json --data_root data/vaihingen --exp_name work_dirs/vaihingen --ckpt work_dirs/vaihingen/BEST_CHECKPOINT.ckpt --tta none --override save_preds=True --masks_output_dir work_dirs/vaihingen/predictions --metrics_json work_dirs/vaihingen/test.json
```

The per-class table and JSON include intersection over union and F1 scores. For Vaihingen and Potsdam, the default class range for mean scores includes the first five classes. For LoveDA, it includes all seven classes. Predictions from `test.py` are color images when enabled. Predictions from `online_test.py` are grayscale class-index images.

FTH diagnostics
---------------

The diagnostic command compares predictions before and after flow transport on the evaluation dataset:

```bash
python -m fcmnet --mode diag_fth -c configs/vaihingen/fcmnet.json --data_root data/vaihingen --ckpt work_dirs/vaihingen/BEST_CHECKPOINT.ckpt --metrics_json work_dirs/vaihingen/fth.json
```

The output includes aggregate metrics and changes grouped by distance to the label boundary. Use the same model settings as the checkpoint.

Command reference
-----------------

| Option | Purpose |
| --- | --- |
| `-c, --config` | Dataset JSON configuration |
| `--data_root` | Override the dataset root |
| `--seed` | Training random seed |
| `--epoch` | Maximum training epochs |
| `--exp_name` | Output directory |
| `--backbone` | timm backbone name |
| `--backbone_pretrained` | Local backbone weights |
| `--resume_ckpt` | Resume a training checkpoint |
| `--ckpt` | Checkpoint for testing or diagnostics |
| `--tta` | Inference mode |
| `--weights` | Choose `auto`, `online`, or `ema` checkpoint weights |
| `--masks_output_dir` | Prediction output directory |
| `--metrics_json` | Metrics JSON output path |
| `--override` | Override one configuration value using `KEY=VALUE` |

Run data loading checks with `python -m unittest discover -s tests -v`.
