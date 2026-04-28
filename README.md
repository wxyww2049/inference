## Environment Preparation

```bash
    conda env create -f environment.yml
    conda activate freq_dit
```

## Download Models

```bash
    hf download Tongyi-MAI/Z-Image --local-dir ./z_image
```

## Checkpoint Preparation

Before running inference, download the required checkpoints and datasets from the repository root:

```bash
    modelscope download --dataset wxyww2049/ckpts --local_dir ./
    modelscope download --dataset wxyww2049/datasets --local_dir ./
```

## Inference on demo_dataset

We provide the `inference.py` script to offer a simplest and fastest way for you to run our model.

```bash
    tar -xvf demo_dataset.tar --strip-components=7
    bash scripts/inference.sh
```
