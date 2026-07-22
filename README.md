# Inference Artifact Evaluation

This repository provides the inference demo for the artifact evaluation. The
commands below run directly on a GPU compute node; they do not submit a Slurm
job or invoke any other scheduler.

## Hardware and software requirements

- Linux x86-64
- One NVIDIA CUDA GPU with 80 GiB memory recommended (tested on an NVIDIA A800)
- An NVIDIA driver compatible with the CUDA 12.4 PyTorch wheels
- At least 64 GiB of host memory recommended
- At least 60 GiB of free disk space recommended
- Conda, Git, and network access to Hugging Face and ModelScope

Make sure the GPU is visible before starting:

```bash
nvidia-smi
```

## One-command reproduction

Clone the repository, enter it on the GPU compute node, and run:

```bash
git clone https://github.com/wxyww2049/inference.git
cd inference
bash run_ae.sh
```

`run_ae.sh` performs the full workflow:

1. Creates the `freq_dit` Conda environment, or synchronizes an existing one
   with `environment.yml`.
2. Downloads and verifies the Tongyi-MAI/Z-Image base model.
3. Downloads the reconstruction checkpoints and demo dataset from ModelScope.
4. Extracts `demo_dataset` with the path layout expected by `inference.py`.
5. Verifies all required files and confirms that PyTorch can access CUDA.
6. Runs the 128-sample inference demo and saves the console output to
   `ae_inference.log`.

All downloads support resuming, and the script is safe to rerun. Hugging Face
Xet transport is disabled by default because standard HTTP is more reliable on
proxied systems. To use Xet explicitly, run:

```bash
HF_HUB_DISABLE_XET=0 bash run_ae.sh
```

The environment and log file names can also be overridden:

```bash
ENV_NAME=freq_dit LOG_FILE=/path/to/inference.log bash run_ae.sh
```

## Expected result

On one NVIDIA A800, the inference portion takes approximately 9 minutes after
all assets and the environment are ready. A successful run ends with
`Finished 128 / 128` and exits with code 0. One reference run produced:

| Metric | Value |
| --- | ---: |
| MSE | 0.0418930054 |
| PSNR | 13.8203125 |
| LPIPS | 0.1639876384 |
| MS-SSIM | 0.9205371924 |
| NDVI | 0.1127691441 |

Small numerical differences across GPU models and software platforms are
expected. Warnings about `MultiScaleDeformableAttention` and deprecated
Torchvision `pretrained` arguments are non-fatal for this demo.

## Manual reproduction

The same workflow can be run step by step from the repository root.

### 1. Create the environment

```bash
conda env create -f environment.yml
conda activate freq_dit
python -m pip check
```

If `freq_dit` already exists, synchronize it instead:

```bash
conda env update -n freq_dit -f environment.yml --prune
conda activate freq_dit
```

### 2. Download the base model

```bash
export HF_HUB_DISABLE_XET=1
hf download Tongyi-MAI/Z-Image --local-dir ./z_image
```

### 3. Download checkpoints and demo data

```bash
modelscope download --dataset wxyww2049/ckpts --local_dir ./ckpts
modelscope download \
    --dataset wxyww2049/datasets \
    inference_demo_dataset.tar \
    --local_dir ./
```

### 4. Extract and run

```bash
tar -xf inference_demo_dataset.tar --strip-components=6
bash scripts/inference.sh 2>&1 | tee ae_inference.log
```

The inference command must be run on a node where CUDA is visible. No Slurm
commands are required or included in the scripts.
