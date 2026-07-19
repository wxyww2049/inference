#!/bin/bash
#SBATCH --job-name=freq-dit-smoke
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail

source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate freq_dit

# Leave this array empty to use initialized weights. Uncomment any available
# checkpoint independently; a supplied but invalid path fails explicitly.
checkpoint_args=()
# checkpoint_args+=(--comp_ckpt "ckpts/best_epoch119_L103.81_psnr-14.03_ssim-0.6057.pth.tar")
# checkpoint_args+=(--vae_ckpt "ckpts/epoch_000216_rec_0.098318.ckpt")
# checkpoint_args+=(--model_ckpt "ckpts/model.safetensors")

python inference.py \
    "${checkpoint_args[@]}" \
    --pretrained_model_name_or_path z_image \
    --vector_sub_path vectors \
    --batch_size 8 \
    --num_inference_steps 23 \
    --data_root  demo_dataset \
    --latent_norm 1
