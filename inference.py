import os
import argparse, json
import logging

import lpips
from pytorch_msssim import ms_ssim
import torch.nn.functional as F

import torch
import transformers

# diffusers 0.37 registers optional attention custom ops with string annotations,
# which torch 2.4 cannot infer. Temporarily take its pre-2.4 no-op registration
# path; Z-Image inference still uses PyTorch's native attention implementation.
_torch_version = torch.__version__
if _torch_version.startswith("2.4."):
    torch.__version__ = "2.3.0"
try:
    import diffusers
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers import ZImageTransformer2DModel
finally:
    torch.__version__ = _torch_version

from tqdm import tqdm
# from diffusers.image_processor import VaeImageProcessor
from accelerate import Accelerator
from accelerate.logging import get_logger
from safetensors.torch import load_file
from accelerate.utils import set_seed

from src.utils.metric import RunningAverage, calculation_psnr
# from HL_CompNet.model.CompTemNet_v5 import CompNet_TimeBatch
from HL_CompNet.model.interact import CompNet_TimeBatch_SPIM_final
from src.datatsets.interact_dataset import TiffTemporalDataset, collate_fn
from src.utils.vectorize import load_z_image_text_processer, encode_prompt
from src.models.z_image.model import Z_Transformer
from src.utils.freq_infer import batch_tiff_reconstruction
from src.utils.utils import preserve_requires_grad
from src.utils.vis import log_reconstruction
from HL_CompNet.model.AutoEncoder_kl import AutoencoderKL

# os.environ['NCCL_P2P_DISABLE'] = '1'
# os.environ['NCCL_IB_DISABLE'] = '1'
logger = get_logger(__name__, log_level="INFO")

def calculate_lpips(lpips_fn, img1, img2):
    img1_in = img1[:, [3, 2, 1], :, :]
    img2_in = img2[:, [3, 2, 1], :, :]
    distance = lpips_fn(img1_in, img2_in)
    return distance.mean()

def calculate_ndvi_mae(real: torch.Tensor, rec: torch.Tensor, red_idx=3, nir_idx=7) -> float:
    real_red = real[:, red_idx]
    real_nir = real[:, nir_idx]
    rec_red = rec[:, red_idx]
    rec_nir = rec[:, nir_idx]

    # 添加极小值 epsilon 1e-8 防止除以 0
    real_ndvi = (real_nir - real_red) / (real_nir + real_red + 1e-8)
    rec_ndvi = (rec_nir - rec_red) / (rec_nir + rec_red + 1e-8)

    return F.l1_loss(real_ndvi, rec_ndvi).item()


def require_checkpoint(path, argument_name):
    """Return a normalized checkpoint path, or fail clearly if it was supplied incorrectly."""
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{argument_name} was provided, but the checkpoint does not exist: {path}"
        )
    return path


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="testing script.")
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="",)
    parser.add_argument("--comp_ckpt", type=str, default=None)
    parser.add_argument("--vae_ckpt", type=str, default=None)
    parser.add_argument("--vector_sub_path", type=str, default=None)
    parser.add_argument("--latent_norm", type=bool, default=False,)
    parser.add_argument("--model_ckpt", type=str, default=None)
    parser.add_argument("--data_root",type=str,default="")
    parser.add_argument("--work_dir",type=str,default="output/test_result")
    parser.add_argument("--cache_dir",type=str,default="cache")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution",type=int,default=512,)
    parser.add_argument("--num_inference_steps",type=int,default=23,)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--dataloader_num_workers",type=int,default=0,)
    parser.add_argument("--mixed_precision",type=str,default="bf16",choices=["no", "fp16", "bf16"])
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed running: local_rank")
    parser.add_argument("--debug", type=bool, default=False)
    parser.add_argument("--skip", type=int, default=0)

    args = parser.parse_args(input_args)
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank
    args.revision = None
    args.variant = None

    return args

def main(args):
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
    )
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )

    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_warning()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()
    if args.seed is not None:
        set_seed(args.seed)

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
    
    is_load_text_encoder = args.vector_sub_path is None
    if is_load_text_encoder:
        text_tokenizer, text_encoder = load_z_image_text_processer(
            args.pretrained_model_name_or_path,
            device=accelerator.device,
            weight_dtype=weight_dtype,
        )
    else:
        text_tokenizer, text_encoder = None, None

    # Preprocessing the datasets.
    val_dataset = TiffTemporalDataset(data_root=args.data_root, vector_sub_path=args.vector_sub_path)
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset,
        shuffle=True,
        collate_fn=collate_fn,
        # One dataset item already contains the required 4x4 spatial grid.
        # Keep the smoke run to a single grid to reduce host/GPU memory use.
        batch_size=2,
        num_workers=args.dataloader_num_workers,
    )

    # Keep the README behavior for the Z-Image base model.
    transformer = ZImageTransformer2DModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="transformer",
        revision=args.revision,
        variant=args.variant,
    )
    transformer = Z_Transformer(
        transformer,
        num_metadata=val_dataset.num_metadata,
        use_cond=True,
        cond_channels=16,
    ).to(accelerator.device, dtype=weight_dtype)

    if args.model_ckpt:
        transformer_ckpt = require_checkpoint(args.model_ckpt, "--model_ckpt")
        logger.info(f"Loading MMDiT checkpoint from {transformer_ckpt}")
        model_state_dict = load_file(transformer_ckpt)
        transformer.load_state_dict(model_state_dict, strict=True)
    else:
        logger.warning(
            "No --model_ckpt provided; keeping the Z-Image base weights and "
            "the initialized weights of the added modules."
        )
    transformer.requires_grad_(False)
    
    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="scheduler",
    )
    
    compresser = CompNet_TimeBatch_SPIM_final(out_channel_N=192, out_channel_M=320, lamb=8192, band=12, grid_dim=4)
    if args.comp_ckpt:
        comp_ckpt = require_checkpoint(args.comp_ckpt, "--comp_ckpt")
        logger.info(f"Loading compression checkpoint from {comp_ckpt}")
        model_state_dict = torch.load(comp_ckpt, map_location="cpu")["state_dict"]
        model_state_dict = {k.replace("module.", ""): v for k, v in model_state_dict.items()}
        model_state_dict = {
            k: v
            for k, v in model_state_dict.items()
            if not k.startswith("post_decoder.") or k.startswith("comp_Encoder.")
        }
        missing_keys, unexpected_keys = compresser.load_state_dict(
            model_state_dict, strict=False
        )
        assert not unexpected_keys, f"Unexpected compression-model keys: {unexpected_keys}"
        logger.info(f"Compression checkpoint loaded; missing keys: {len(missing_keys)}")
    else:
        logger.warning("No --comp_ckpt provided; using random compression-model weights.")

    vqvae_encoder = AutoencoderKL(out_channel_N=192, band=12, z_dim=16)
    if args.vae_ckpt:
        vae_ckpt = require_checkpoint(args.vae_ckpt, "--vae_ckpt")
        logger.info(f"Loading VAE checkpoint from {vae_ckpt}")
        eqvae_state_dict = torch.load(vae_ckpt, map_location="cpu")["state_dict"]
        missing_keys, unexpected_keys = vqvae_encoder.load_state_dict(
            eqvae_state_dict, strict=False
        )
        assert not missing_keys, f"Missing VAE keys: {missing_keys}"
        logger.info(f"VAE checkpoint loaded; unexpected keys: {len(unexpected_keys)}")
    else:
        logger.warning("No --vae_ckpt provided; using random VAE weights.")
    compresser.comp_Encoder = vqvae_encoder.encoder
    compresser.quant_conv_l = vqvae_encoder.quant_conv
    vqvae_encoder = vqvae_encoder.to(accelerator.device, dtype=weight_dtype)

    compresser = compresser.to(accelerator.device, dtype=weight_dtype)
    compresser.requires_grad_(False)
    compresser.eval()

    transformer, val_dataloader = accelerator.prepare(
        transformer, val_dataloader
    )

    lpips_fn = lpips.LPIPS(net='alex').to(accelerator.device)
    lpips_fn.eval()

    latent_mean = torch.tensor([
       -0.4071, -0.3410, -0.5936, 0.7223, 2.4129, 1.8060, -0.0169, -0.2507,
        0.6652, -1.2456, 0.8975, 1.1636, 0.6209, -1.1012, -0.2767, 2.2145
    ]).to(accelerator.device, dtype=weight_dtype).view(1, -1, 1, 1)
    latent_std = torch.tensor([
        4.7882, 3.7170, 4.9657, 2.9905, 6.7911, 3.5207, 4.6405, 4.8393,
        3.1742, 3.5015, 3.5658, 4.4390, 5.2962, 4.5084, 3.2202, 5.2811
    ]).to(accelerator.device, dtype=weight_dtype).view(1, -1, 1, 1)
    batch_size = args.batch_size

    MAX_VAL = 4000
    running_mse_average, running_psnr_average = RunningAverage(), RunningAverage()
    running_lpips_average, running_mssim_average = RunningAverage(), RunningAverage()
    # running_noise_mse_average, running_noise_psnr_average = RunningAverage(), RunningAverage()
    running_ndvi_average = RunningAverage()
    MEAN = torch.from_numpy(val_dataset.mean).to(accelerator.device, dtype=torch.float32)
    STD = torch.from_numpy(val_dataset.std).to(accelerator.device, dtype=torch.float32)

    num_chunk = 16
    num_t = 8
    total_len = len(val_dataset) * num_t * num_chunk
    finished = 0
    with torch.no_grad():
        for idx, batch in tqdm(enumerate(val_dataloader)):
            if idx < args.skip:
                continue
            
            freq = batch["freq"].to(accelerator.device, dtype=weight_dtype)
            BS, T, C, H, W = freq.shape
            prompt_embeds = [
                p.to(accelerator.device, dtype=weight_dtype)
                for p in batch["prompts"][:BS]
            ]
            hint_list, latent_z_list = compresser.encode(freq)
            metadata_list = batch["metadata"][:BS].to(accelerator.device, dtype=weight_dtype)
            metadata_list = metadata_list.view(-1, metadata_list.shape[-1])

            for b_idx in range(0, hint_list.shape[0], batch_size):
                # cond = [comp_l, comp_h]
                bs_real = batch_size if b_idx + batch_size <= hint_list.shape[0] else hint_list.shape[0] - b_idx
                true_freq = freq.view(BS * T, C, H, W)[b_idx: b_idx+bs_real]
                hint = hint_list[b_idx: b_idx+bs_real]
                latent_z = latent_z_list[b_idx: b_idx+bs_real]
                b_prompt_embeds = [prompt_embeds[int((b_idx + j) / T)].clone() for j in range(bs_real)]
                norm_metadata = metadata_list[b_idx: b_idx+bs_real]
            
                reconstruction = batch_tiff_reconstruction(
                    transformer=transformer,
                    compresser=compresser,
                    meta_data=norm_metadata,
                    scheduler=noise_scheduler,
                    prompt_embeds=b_prompt_embeds,
                    num_inference_steps=args.num_inference_steps,
                    height=args.resolution,
                    width=args.resolution,
                    output_type="latent",
                    compress_type="hl_decom",
                    cond=hint,
                    enable_bar=False,
                )
                mean = latent_mean.view(1, -1, 1, 1)
                std = latent_std.view(1, -1, 1, 1)
                reconstruction = reconstruction * std + mean
                
                # PSNR & MSE
                reconstruction = vqvae_encoder.decode_z(reconstruction)
                psnr, mse = calculation_psnr(reconstruction, true_freq)
                running_mse_average.update(mse, true_freq.shape[0])
                running_psnr_average.update(psnr, true_freq.shape[0])

                reconstruction = reconstruction * STD + MEAN
                true_freq = true_freq * STD + MEAN

                # NDVI calculated on raw numerical value without z-score normalization
                ndvi = calculate_ndvi_mae(true_freq, reconstruction)
                running_ndvi_average.update(ndvi, true_freq.shape[0])

                reconstruction = torch.clamp(reconstruction / 10000.0, min=0.0, max=1.0)
                true_freq = torch.clamp(true_freq / 10000.0, min=0.0, max=1.0)
                
                # MS-SSIM
                s_val = ms_ssim(
                    true_freq, 
                    reconstruction, 
                    data_range=1.0
                ).item()
                running_mssim_average.update(s_val, true_freq.shape[0])

                reconstruction = reconstruction * 2 - 1
                true_freq = true_freq * 2 - 1
                # LPIPS
                l_val = calculate_lpips(lpips_fn, true_freq, reconstruction).item()
                running_lpips_average.update(l_val, true_freq.shape[0])                

                logger.info(f"MSE:{running_mse_average.get_average()}, PSNR:{running_psnr_average.get_average()}")
                logger.info(f"LPIPS:{running_lpips_average.get_average()}, MSSIM:{running_mssim_average.get_average()}")
                logger.info(f"NDVI:{running_ndvi_average.get_average()}")

                finished += bs_real
                logger.info(f"Finished {finished} / {total_len}")
                # logger.info(f"Upper Bound MSE:{running_ub_mse_average.get_average()}, Upper Bound PSNR:{running_ub_psnr_average.get_average()}")
                # logger.info(f"Noise MSE:{running_noise_mse_average.get_average()}, Noise PSNR:{running_noise_psnr_average.get_average()}")
    
    logger.info(f"MSE:{running_mse_average.get_average()}, PSNR:{running_psnr_average.get_average()}")
    logger.info(f"LPIPS:{running_lpips_average.get_average()}, MS-SSIM:{running_mssim_average.get_average()}")
    print(f"NDVI:{running_ndvi_average.get_average()}")
            

if __name__ == "__main__":
    args = parse_args()
    main(args)
