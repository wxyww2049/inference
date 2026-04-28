from typing import Optional, Tuple

import torch
import torch.nn as nn
import numpy as np

from ..module.vae import EQVAE_Encoder, EQVAE_Decoder

class DiagonalGaussianDistribution(object):
    def __init__(self, parameters: torch.Tensor, deterministic: bool = False):
        self.parameters = parameters
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        self.logvar = torch.clamp(self.logvar, -30.0, 10.0)

        self.deterministic = deterministic
        self.std = torch.exp(0.5 * self.logvar)
        self.var = torch.exp(self.logvar)
        if self.deterministic:
            self.var = self.std = torch.zeros_like(
                self.mean, device=self.parameters.device, dtype=self.parameters.dtype
            )

    def sample(self, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        # make sure sample is on the same device as the parameters and has same dtype
        sample = torch.randn(self.mean.shape).to(
            device=self.parameters.device, dtype=self.parameters.dtype
        )
        x = self.mean + self.std * sample
        return x

    def kl(self, other: "DiagonalGaussianDistribution" = None) -> torch.Tensor:
        if self.deterministic:
            return torch.Tensor([0.0])
        else:
            if other is None:
                return 0.5 * torch.sum(
                    torch.pow(self.mean, 2) + self.var - 1.0 - self.logvar,
                    dim=[1, 2, 3],
                )
            else:
                return 0.5 * torch.sum(
                    torch.pow(self.mean - other.mean, 2) / other.var
                    + self.var / other.var
                    - 1.0
                    - self.logvar
                    + other.logvar,
                    dim=[1, 2, 3],
                )

    def nll(self, sample: torch.Tensor, dims: Tuple[int, ...] = [1, 2, 3]) -> torch.Tensor:
        if self.deterministic:
            return torch.Tensor([0.0])
        logtwopi = np.log(2.0 * np.pi)
        return 0.5 * torch.sum(
            logtwopi + self.logvar + torch.pow(sample - self.mean, 2) / self.var,
            dim=dims,
        )

    def mode(self) -> torch.Tensor:
        return self.mean



class AutoencoderKL(nn.Module):
    def __init__(
            self,
            out_channel_N: int,
            band: int = 12,
            z_dim: int = 16,
            ):
        super().__init__()
        self.encoder = EQVAE_Encoder(
            ch=out_channel_N,
            ch_mult=(1, 2, 4, 4),
            num_res_blocks=2,
            attn_resolutions=[],
            dropout=0.0,
            resamp_with_conv=True,
            in_channels=band,
            resolution=512,
            z_channels=z_dim,
            double_z=True,
        )
        self.quant_conv = torch.nn.Conv2d(2 * z_dim, 2 * z_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(z_dim, z_dim, 1)

        self.decoder = EQVAE_Decoder(
            ch=out_channel_N,
            ch_mult=(1, 2, 4, 4),
            num_res_blocks=2,
            attn_resolutions=[],
            dropout=0.0,
            resamp_with_conv=True,
            in_channels=band,
            resolution=512,
            z_channels=z_dim,
            out_ch=band
        )


    @torch.no_grad()
    def encode_z(self, x):
        if x.ndim == 5:
            latent_z_list = []
            for t_idx in range(x.shape[1]):
                comp_z = self.encoder(x[:, t_idx])
                pre_latent_z = self.quant_conv(comp_z)
                t_posterior_z = DiagonalGaussianDistribution(pre_latent_z)
                latent_z_list.append(t_posterior_z.sample())
            return latent_z_list
        
        elif x.ndim == 4:
            comp_z = self.encoder(x)
            pre_latent_z = self.quant_conv(comp_z)
            t_posterior_z = DiagonalGaussianDistribution(pre_latent_z)
            return t_posterior_z.sample()
    
    @torch.no_grad()
    def decode_z(self, z):
        z = self.post_quant_conv(z)
        dec = self.decoder(z)
        return dec