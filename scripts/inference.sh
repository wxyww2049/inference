#!/usr/bin/env bash

set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

python inference.py \
    --pretrained_model_name_or_path z_image \
    --comp_ckpt ckpts/best_epoch119_L103.81_psnr-14.03_ssim-0.6057.pth.tar \
    --vae_ckpt ckpts/epoch_000216_rec_0.098318.ckpt \
    --vector_sub_path vectors \
    --model_ckpt ckpts/model.safetensors \
    --batch_size 8 \
    --num_inference_steps 23 \
    --data_root  demo_dataset \
    --latent_norm 1
