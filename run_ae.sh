#!/usr/bin/env bash

set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

ENV_NAME="${ENV_NAME:-freq_dit}"
ENV_FILE="${ENV_FILE:-$ROOT_DIR/environment.yml}"
LOG_FILE="${LOG_FILE:-$ROOT_DIR/ae_inference.log}"

log() {
    printf '[AE] %s\n' "$*"
}

die() {
    printf '[AE] ERROR: %s\n' "$*" >&2
    exit 1
}

require_file() {
    [[ -s "$1" ]] || die "Required file is missing or empty: $1"
}

on_error() {
    local status=$?
    printf '[AE] ERROR: command failed at line %s (exit code %s).\n' \
        "${BASH_LINENO[0]}" "$status" >&2
    exit "$status"
}
trap on_error ERR

command -v conda >/dev/null 2>&1 || die "Conda is not available in PATH."
command -v nvidia-smi >/dev/null 2>&1 || \
    die "nvidia-smi is unavailable. Run this script directly on an NVIDIA GPU compute node."
nvidia-smi -L >/dev/null 2>&1 || \
    die "No NVIDIA GPU is visible. Run this script inside a GPU compute allocation."

available_kb="$(df -Pk "$ROOT_DIR" | awk 'NR == 2 {print $4}')"
if [[ "$available_kb" -lt 62914560 ]]; then
    log "WARNING: less than 60 GiB is free in the repository filesystem."
fi

# Make `conda activate` available in non-interactive shells.
eval "$(conda shell.bash hook)"

if conda env list | awk 'NF && $1 !~ /^#/ {print $1}' | grep -Fxq "$ENV_NAME"; then
    log "Updating existing Conda environment '$ENV_NAME' from environment.yml ..."
    conda env update --name "$ENV_NAME" --file "$ENV_FILE" --prune
else
    log "Creating Conda environment '$ENV_NAME' from environment.yml ..."
    conda env create --name "$ENV_NAME" --file "$ENV_FILE"
fi

conda activate "$ENV_NAME"
python -m pip check

# Standard HTTP proved more reliable than the Xet transport on proxied systems.
# Set HF_HUB_DISABLE_XET=0 before invoking this script to opt back into Xet.
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

log "Downloading/verifying the Z-Image base model (downloads resume automatically) ..."
hf download Tongyi-MAI/Z-Image --local-dir "$ROOT_DIR/z_image"

log "Downloading/verifying reconstruction checkpoints ..."
modelscope download --dataset wxyww2049/ckpts --local_dir "$ROOT_DIR/ckpts"

log "Downloading/verifying the demo dataset archive ..."
modelscope download \
    --dataset wxyww2049/datasets \
    inference_demo_dataset.tar \
    --local_dir "$ROOT_DIR"

require_file "$ROOT_DIR/inference_demo_dataset.tar"
log "Extracting the demo dataset ..."
tar -xf "$ROOT_DIR/inference_demo_dataset.tar" --strip-components=6 -C "$ROOT_DIR"

require_file "$ROOT_DIR/ckpts/best_epoch119_L103.81_psnr-14.03_ssim-0.6057.pth.tar"
require_file "$ROOT_DIR/ckpts/epoch_000216_rec_0.098318.ckpt"
require_file "$ROOT_DIR/ckpts/model.safetensors"
require_file "$ROOT_DIR/z_image/transformer/diffusion_pytorch_model.safetensors.index.json"
require_file "$ROOT_DIR/z_image/text_encoder/model.safetensors.index.json"
[[ -d "$ROOT_DIR/demo_dataset/tiff" ]] || die "demo_dataset/tiff was not extracted."
[[ -d "$ROOT_DIR/demo_dataset/meta" ]] || die "demo_dataset/meta was not extracted."
[[ -d "$ROOT_DIR/demo_dataset/vectors" ]] || die "demo_dataset/vectors was not extracted."

log "Checking indexed Z-Image weight shards ..."
python - <<'PY'
import json
from pathlib import Path

indexes = (
    Path("z_image/text_encoder/model.safetensors.index.json"),
    Path("z_image/transformer/diffusion_pytorch_model.safetensors.index.json"),
)
missing = []
for index_path in indexes:
    data = json.loads(index_path.read_text())
    for name in sorted(set(data["weight_map"].values())):
        path = index_path.parent / name
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(str(path))
if missing:
    raise SystemExit("Missing model shards:\n  " + "\n  ".join(missing))
print("All indexed model shards are present.")
PY

log "Checking PyTorch CUDA access ..."
python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access CUDA on this node.")
device = torch.cuda.get_device_properties(0)
print(f"PyTorch: {torch.__version__}")
print(f"CUDA runtime: {torch.version.cuda}")
print(f"GPU: {device.name} ({device.total_memory / 2**30:.1f} GiB)")
if device.total_memory < 60 * 2**30:
    print("WARNING: this demo was validated on an 80 GiB NVIDIA A800 GPU.")
PY

log "Starting inference. Output is also saved to $LOG_FILE"
bash "$ROOT_DIR/scripts/inference.sh" 2>&1 | tee "$LOG_FILE"
log "Inference completed successfully."
