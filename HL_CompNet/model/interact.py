import math

from typing import Optional
import torch
import torch.nn as nn

from einops import rearrange
import numpy as np

from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F

from .DWT import DWT, IWT
from compressai.layers import GDN
from .bitEstimator import BitEstimator
# from diffusers.models.normalization import RMSNorm
from torch.nn import RMSNorm
import random

from ..module.spim_local import MYTransformerEncoderLayer as spim


class DiagonalGaussianDistribution(object):
    def __init__(self, parameters: torch.Tensor, deterministic: bool = False):
        self.parameters = parameters
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        self.logvar = torch.clamp(self.logvar, -30.0, 10.0)
        # self.logvar = 2 * torch.tanh(self.logvar / 2)
        # self.logvar = torch.clamp(self.logvar, -10.0, 2.0)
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

    def nll(self, sample: torch.Tensor, dims = [1, 2, 3]) -> torch.Tensor:
        if self.deterministic:
            return torch.Tensor([0.0])
        logtwopi = np.log(2.0 * np.pi)
        return 0.5 * torch.sum(
            logtwopi + self.logvar + torch.pow(sample - self.mean, 2) / self.var,
            dim=dims,
        )

    def mode(self) -> torch.Tensor:
        return self.mean


class DualGMMEntropy(nn.Module):
    def __init__(self, num_filters=128, kernel = (5,5)):
        super(DualGMMEntropy, self).__init__()
        self.maskedconv = CheckboardMaskedConv2d(
            num_filters * 2, num_filters*2, 5, stride=1, padding=2)
        
        torch.nn.init.xavier_uniform_(self.maskedconv.weight.data, gain=1)
        torch.nn.init.constant_(self.maskedconv.bias.data, 0.0)
        
        self.conv1 = nn.Conv2d(num_filters*4, 640, 1, stride=1)
        self.leaky_relu1 = nn.LeakyReLU()
        self.conv2 = nn.Conv2d(640, 640, 1, stride=1)
        self.leaky_relu2 = nn.LeakyReLU()
        
        self.conv3 = nn.Conv2d(640, 640 * 2, 1, stride=1)
        self.leaky_relu3 = nn.LeakyReLU()
        self.convh = nn.Conv2d(640, num_filters * 9, 1, stride=1, bias=False)
        self.convl = nn.Conv2d(640, num_filters * 9, 1, stride=1, bias=False)

        self.softmax = nn.Softmax(dim=-1)
        self.dwt = DWT()

    def forward(self, x_l, x_h, y_l, y_h):
        
        y = torch.cat((y_l, y_h), 1)
        y = self.maskedconv(y)
        sigma = torch.cat((x_l, x_h), 1)
        # print(y.shape)
        x = torch.cat([y, sigma], dim=1)
        # print(x.shape)
        x = self.leaky_relu1(self.conv1(x))
        x = self.leaky_relu2(self.conv2(x))
        x = self.leaky_relu3(self.conv3(x))
        
        x_l, x_h = torch.split(x, split_size_or_sections=int(x.shape[1]/2), dim=1)
        
        x_l = self.convl(x_l)
        x_h = self.convh(x_h) 
        
        prob0, mean0, scale0, prob1, mean1, scale1, prob2, mean2, scale2 = \
            torch.split(x_l, split_size_or_sections=int(x_l.shape[1]/9), dim=1)

        # ---- scale: softplus + eps + clamp ----
        scale0 = F.softplus(scale0) + 1e-4
        scale1 = F.softplus(scale1) + 1e-4
        scale2 = F.softplus(scale2) + 1e-4
        scale0 = scale0.clamp(1e-4, 100.0)
        scale1 = scale1.clamp(1e-4, 100.0)
        scale2 = scale2.clamp(1e-4, 100.0)

        # ---- weights: softmax then clamp_min then renorm ----
        probs = torch.stack([prob0, prob1, prob2], dim=-1)
        probs_l = torch.softmax(probs, dim=-1)
        probs_l = probs_l.clamp_min(1e-6)
        probs_l = probs_l / probs_l.sum(dim=-1, keepdim=True)

        means_l = torch.stack([mean0, mean1, mean2], dim=-1)
        variances_l = torch.stack([scale0, scale1, scale2], dim=-1)
                
        prob0, mean0, scale0, prob1, mean1, scale1, prob2, mean2, scale2 = \
            torch.split(x_h, split_size_or_sections=int(x_h.shape[1]/9), dim=1)

        # ---- scale: softplus + eps + clamp ----
        scale0 = F.softplus(scale0) + 1e-4
        scale1 = F.softplus(scale1) + 1e-4
        scale2 = F.softplus(scale2) + 1e-4
        scale0 = scale0.clamp(1e-4, 100.0)
        scale1 = scale1.clamp(1e-4, 100.0)
        scale2 = scale2.clamp(1e-4, 100.0)

        # ---- weights: softmax then clamp_min then renorm ----
        probs = torch.stack([prob0, prob1, prob2], dim=-1)
        probs_h = torch.softmax(probs, dim=-1)
        probs_h = probs_h.clamp_min(1e-6)
        probs_h = probs_h / probs_h.sum(dim=-1, keepdim=True)

        means_h = torch.stack([mean0, mean1, mean2], dim=-1)
        variances_h = torch.stack([scale0, scale1, scale2], dim=-1)
            
        return [means_l, variances_l, probs_l], [means_h, variances_h, probs_h]


class CheckboardMaskedConv2d(nn.Conv2d):
    """
    Reference: https://github.com/JiangWeibeta/Checkerboard-Context-Model-for-Efficient-Learned-Image-Compression
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.register_buffer("mask", torch.zeros_like(self.weight.data))

        self.mask[:, :, 0::2, 1::2] = 1
        self.mask[:, :, 1::2, 0::2] = 1

    def forward(self, x):
        self.weight.data *= self.mask
        out = super().forward(x)
        return out


class Enc(nn.Module):
    def __init__(self, out_channel_N=192, out_channel_M = 192):
        super(Enc, self).__init__()
        
        self.dwt = DWT()
        
        self.conv1  = nn.Conv2d(out_channel_N, out_channel_N // 4, 3, 1, 1)
        self.conv2  = nn.Conv2d(out_channel_N, out_channel_N // 4, 3, 1, 1)
        
        self.encoder_l =  nn.Conv2d(out_channel_N // 2, out_channel_M, 3, stride=1, padding=1)        
        self.encoder_h =  nn.Conv2d(6 * out_channel_N // 4, out_channel_M, 3, stride=1, padding=1)

    def forward(self, l, h):
        
        l = self.conv1(l)
        h = self.conv2(h)
        
        l_ll, l_hl, l_lh, l_hh = self.dwt(l)
        h_ll, h_hl, h_lh, h_hh = self.dwt(h)
        
        x_l = torch.cat((l_ll, h_ll), 1)
        
        x_h = torch.cat((l_hl, h_hl, l_lh , h_lh, l_hh , h_hh), 1)
        
        x_l = self.encoder_l(x_l)
        x_h = self.encoder_h(x_h)
        
        return x_l, x_h
    



class Dec(nn.Module):
    def __init__(self, out_channel_N=192, out_channel_M = 192):
        super(Dec, self).__init__()
        self.dwt = DWT()
        self.upl = nn.ConvTranspose2d(out_channel_N, out_channel_M // 4, 3, stride=2, padding=1, output_padding = 1)
        self.uph = nn.ConvTranspose2d(out_channel_N, out_channel_M // 4, 3, stride=2, padding=1, output_padding = 1)
        
        self.dec_l = nn.ConvTranspose2d(out_channel_M // 2, out_channel_M, 3, stride=2, padding=1, output_padding = 1)
        self.dec_h = nn.ConvTranspose2d(6 * out_channel_M // 4, out_channel_M, 3, stride=2, padding=1, output_padding = 1)

    def forward(self, l, h):
        
        l =self.upl(l)
        h =self.uph(h)
        
        l_ll, l_hl, l_lh, l_hh = self.dwt(l)
        h_ll, h_hl, h_lh, h_hh = self.dwt(h)
        
        x_l = torch.cat((l_ll, h_ll), 1)
        x_h = torch.cat((l_hl, h_hl, l_lh , h_lh, l_hh , h_hh), 1)
        
        x_l = self.dec_l(x_l)
        x_h = self.dec_h(x_h)
        
        return x_l, x_h


class Analysis_net(nn.Module):
    '''
    Analysis net
    '''
    def __init__(self, out_channel_N=192, out_channel_M=320, inpband = 4):
        super(Analysis_net, self).__init__()
        
        self.conv = nn.Conv2d(inpband, out_channel_N, 5, 2, padding = 2)
        self.gdn = GDN(out_channel_N)
        
        self.first_conv_l = nn.Conv2d(out_channel_N, out_channel_N, 5, 2, padding = 2)
        self.first_conv_h = nn.Conv2d(out_channel_N, out_channel_N, 5, 2, padding = 2)
        self.gdn1 = GDN(out_channel_N)
        self.gdn2 = GDN(out_channel_N)
                
        self.enc1 = Enc(out_channel_N, out_channel_N)   
        self.gdn3_l = GDN(out_channel_N)
        self.gdn3_h = GDN(out_channel_N)
        self.enc2 = Enc(out_channel_N, out_channel_M)        
        
    def forward(self, x):
        
        x = self.gdn(self.conv(x))
        l = self.gdn1(self.first_conv_l(x))
        h = self.gdn2(self.first_conv_h(x))
                
        x_l, x_h = self.enc1(l, h)
        x_l = self.gdn3_l(x_l)
        x_h = self.gdn3_h(x_h)
        x_l, x_h = self.enc2(x_l, x_h)
        return x_l, x_h







class new_Analysis_net(nn.Module):
    '''
    Analysis net
    '''
    def __init__(self, out_channel_N=192, out_channel_M=320, inpband = 4):
        super(new_Analysis_net, self).__init__()
        
        self.conv = nn.Conv2d(inpband, out_channel_N, 5, 1, padding = 2)
        self.gdn = GDN(out_channel_N)
        
        self.first_conv_l = nn.Conv2d(out_channel_N, out_channel_N, 5, 2, padding = 2)
        self.first_conv_h = nn.Conv2d(out_channel_N, out_channel_N, 5, 2, padding = 2)
        self.gdn1 = GDN(out_channel_N)
        self.gdn2 = GDN(out_channel_N)
                
        self.enc1 = Enc(out_channel_N, out_channel_N)   
        self.gdn3_l = GDN(out_channel_N)
        self.gdn3_h = GDN(out_channel_N)
        self.enc2 = Enc(out_channel_N, out_channel_N)       
        
        self.gdn4_l = GDN(out_channel_N)
        self.gdn4_h = GDN(out_channel_N)

        self.second_conv_l = nn.Conv2d(out_channel_N, out_channel_M, 5, 2, padding = 2)
        self.second_conv_h = nn.Conv2d(out_channel_N, out_channel_M, 5, 2, padding = 2)
        
    def forward(self, x):
        #print("new_Analysis_net1: xmean/std/max/min", torch.mean(x), torch.std(x), torch.max(x), torch.min(x)) 
        x = self.gdn(self.conv(x))
        l = self.gdn1(self.first_conv_l(x))
        h = self.gdn2(self.first_conv_h(x))
        #print("new_Analysis_net2: lmean/std/max/min", torch.mean(l), torch.std(l), torch.max(l), torch.min(l)) 
        #print("new_Analysis_net2: hmean/std/max/min", torch.mean(h), torch.std(h), torch.max(h), torch.min(h)) 

        x_l, x_h = self.enc1(l, h)
        x_l = self.gdn3_l(x_l)
        x_h = self.gdn3_h(x_h)
        #print("new_Analysis_net3: x_lmean/std/max/min", torch.mean(x_l), torch.std(x_l), torch.max(x_l), torch.min(x_l)) 
        #print("new_Analysis_net3: x_hmean/std/max/min", torch.mean(x_h), torch.std(x_h), torch.max(x_h), torch.min(x_h)) 
        x_l, x_h = self.enc2(x_l, x_h)
        x_l = self.gdn4_l(x_l)
        x_h = self.gdn4_h(x_h)
        #print("new_Analysis_net4: x_lmean/std/max/min", torch.mean(x_l), torch.std(x_l), torch.max(x_l), torch.min(x_l)) 
        #print("new_Analysis_net4: x_hmean/std/max/min", torch.mean(x_h), torch.std(x_h), torch.max(x_h), torch.min(x_h)) 
        x_l = self.second_conv_l(x_l)
        x_h = self.second_conv_h(x_h)
        #print("new_Analysis_net5: x_lmean/std/max/min", torch.mean(x_l), torch.std(x_l), torch.max(x_l), torch.min(x_l)) 
        #print("new_Analysis_net5: x_hmean/std/max/min", torch.mean(x_h), torch.std(x_h), torch.max(x_h), torch.min(x_h)) 

        return x_l, x_h

class new_Compress_Analysis_net_v2(nn.Module):
    '''
    Compress Analysis net for compasentation
    '''
    def __init__(self, out_channel_N=192, out_channel_M=320, inpband = 12):
        super(new_Compress_Analysis_net_v2, self).__init__()
        
        self.conv1 = nn.Conv2d(inpband, out_channel_M, 5, 2, padding = 2)
        self.gdn1 = GDN(out_channel_M)
        
        self.conv2 = nn.Conv2d(out_channel_M, out_channel_M, 5, 2, padding = 2)
        self.gdn2 = GDN(out_channel_M)

        self.conv3 = nn.Conv2d(out_channel_M, out_channel_M, 5, 2, padding = 2)
        self.gdn3 = GDN(out_channel_M)

        self.conv4 = nn.Conv2d(out_channel_M, out_channel_M, 5, 1, padding = 2)
        self.gdn4 = GDN(out_channel_M)
        self.conv5 = nn.Conv2d(out_channel_M, 16, 5, 1, padding = 2)


        
    def forward(self, x):
        #print("new_Compress_Analysis_net1: xmean/std/max/min", torch.mean(x), torch.std(x), torch.max(x), torch.min(x)) 
        x = self.gdn1(self.conv1(x))  #512*512 ->  256*256
        x = self.gdn2(self.conv2(x))  #256*256 -> 128*128
        x = self.gdn3(self.conv3(x))  #128*128 -> 64*64
        x = self.gdn4(self.conv4(x))  #64*64 -> 64*64
        x = self.conv5(x)  #64*64 -> 64*64
        return x


class new_Compress_Analysis_net(nn.Module):
    '''
    Compress Analysis net for compasentation
    '''
    def __init__(self, out_channel_N=192, out_channel_M=320, inpband = 4):
        super(new_Compress_Analysis_net, self).__init__()
        
        self.conv = nn.Conv2d(inpband, out_channel_M, 5, 1, padding = 2)
        self.gdn = GDN(out_channel_M)
        
        self.first_conv_l = nn.Conv2d(out_channel_M, out_channel_M, 5, 2, padding = 2)
        self.first_conv_h = nn.Conv2d(out_channel_M, out_channel_M, 5, 2, padding = 2)
        self.gdn1 = GDN(out_channel_M)
        self.gdn2 = GDN(out_channel_M)
                
        self.enc1 = Enc(out_channel_M, out_channel_M)   
        self.gdn3_l = GDN(out_channel_M)
        self.gdn3_h = GDN(out_channel_M)
        self.enc2 = Enc(out_channel_M, out_channel_M)       
        
        self.gdn4_l = GDN(out_channel_M)
        self.gdn4_h = GDN(out_channel_M)

        self.second_conv_l = nn.Conv2d(out_channel_M, 16, 5, 1, padding = 2)
        self.second_conv_h = nn.Conv2d(out_channel_M, 16, 5, 1, padding = 2)
        
    def forward(self, x):
        #print("new_Compress_Analysis_net1: xmean/std/max/min", torch.mean(x), torch.std(x), torch.max(x), torch.min(x)) 
        x = self.gdn(self.conv(x))  #512*512
        l = self.gdn1(self.first_conv_l(x))  #256*256
        h = self.gdn2(self.first_conv_h(x))  #256*256
        #print("new_Compress_Analysis_net2: lmean/std/max/min", torch.mean(l), torch.std(l), torch.max(l), torch.min(l)) 
        #print("new_Compress_Analysis_net2: hmean/std/max/min", torch.mean(h), torch.std(h), torch.max(h), torch.min(h)) 
                
        x_l, x_h = self.enc1(l, h)  #128*128
        x_l = self.gdn3_l(x_l)
        x_h = self.gdn3_h(x_h)
        #print("new_Compress_Analysis_net3: x_lmean/std/max/min", torch.mean(x_l), torch.std(x_l), torch.max(x_l), torch.min(x_l)) 
        #print("new_Compress_Analysis_net3: x_hmean/std/max/min", torch.mean(x_h), torch.std(x_h), torch.max(x_h), torch.min(x_h)) 
        x_l, x_h = self.enc2(x_l, x_h) #64*64
        x_l = self.gdn4_l(x_l)
        x_h = self.gdn4_h(x_h)
        #print("new_Compress_Analysis_net4: x_lmean/std/max/min", torch.mean(x_l), torch.std(x_l), torch.max(x_l), torch.min(x_l)) 
        #print("new_Compress_Analysis_net4: x_hmean/std/max/min", torch.mean(x_h), torch.std(x_h), torch.max(x_h), torch.min(x_h)) 
        x_l = self.second_conv_l(x_l) #64*64
        x_h = self.second_conv_h(x_h) #64*64
        #print("new_Compress_Analysis_net5: x_lmean/std/max/min", torch.mean(x_l), torch.std(x_l), torch.max(x_l), torch.min(x_l)) 
        #print("new_Compress_Analysis_net5: x_hmean/std/max/min", torch.mean(x_h), torch.std(x_h), torch.max(x_h), torch.min(x_h)) 
        return x_l, x_h


    
       
class Synthesis_net(nn.Module):
    '''
    Decode synthesis
    '''
    def __init__(self, out_channel_N=192, out_channel_M=320, outband = 4):
        super(Synthesis_net, self).__init__()
        
        self.deconv1 = Dec(out_channel_M, out_channel_N)
        self.igdn1_l = GDN(out_channel_N, inverse = True)
        self.igdn1_h = GDN(out_channel_N, inverse = True)
        
        self.deconv2 = Dec(out_channel_N, out_channel_N)
        self.igdn2_l = GDN(out_channel_N, inverse = True)
        self.igdn2_h = GDN(out_channel_N, inverse = True)
        
        self.dec1 = nn.ConvTranspose2d(out_channel_N, out_channel_N, 5, stride=2, padding=2, output_padding = 1)
        self.dec2 = nn.ConvTranspose2d(out_channel_N, out_channel_N, 5, stride=2, padding=2, output_padding = 1)
        self.igdn1 = GDN(out_channel_N, inverse = True)
        self.igdn2 = GDN(out_channel_N, inverse = True)
        
        self.dec3 = nn.ConvTranspose2d(out_channel_N * 2, outband, 5, stride=2, padding=2, output_padding = 1)
        
    def forward(self, x_l, x_h):
                
        x_l, x_h = self.deconv1(x_l, x_h)
        x_l = self.igdn1_l(x_l)
        x_h = self.igdn1_h(x_h)
        
        x_l, x_h = self.deconv2(x_l, x_h) 
        x_l = self.igdn2_l(x_l)
        x_h = self.igdn2_h(x_h)
        
        x_l = self.igdn1(self.dec1(x_l))
        x_h = self.igdn2(self.dec2(x_h))
        
        x = self.dec3(torch.cat((x_l, x_h), 1))
        
        return x


class new_Synthesis_net(nn.Module):
    '''
    Decode synthesis
    '''
    def __init__(self, out_channel_N=192, out_channel_M=320, outband = 4):
        super(new_Synthesis_net, self).__init__()

        self.dec0_l = nn.ConvTranspose2d(out_channel_M, out_channel_N, 5, stride=2, padding=2, output_padding = 1)
        self.dec0_h = nn.ConvTranspose2d(out_channel_M, out_channel_N, 5, stride=2, padding=2, output_padding = 1)
        self.igdn0_l = GDN(out_channel_N, inverse = True)
        self.igdn0_h = GDN(out_channel_N, inverse = True)
        
        self.deconv1 = Dec(out_channel_N, out_channel_N)
        self.igdn1_l = GDN(out_channel_N, inverse = True)
        self.igdn1_h = GDN(out_channel_N, inverse = True)
        
        self.deconv2 = Dec(out_channel_N, out_channel_N)
        self.igdn2_l = GDN(out_channel_N, inverse = True)
        self.igdn2_h = GDN(out_channel_N, inverse = True)
        
        self.dec1 = nn.ConvTranspose2d(out_channel_N, out_channel_N, 5, stride=2, padding=2, output_padding = 1)
        self.dec2 = nn.ConvTranspose2d(out_channel_N, out_channel_N, 5, stride=2, padding=2, output_padding = 1)
        self.igdn1 = GDN(out_channel_N, inverse = True)
        self.igdn2 = GDN(out_channel_N, inverse = True)
        
        self.dec3 = nn.ConvTranspose2d(out_channel_N * 2, outband, 5, stride=1, padding=2, output_padding = 0)
        
    def forward(self, x_l, x_h):
        
        x_l = self.dec0_l(x_l) #32*32 -> 64*64
        x_h = self.dec0_h(x_h)  #32*32 -> 64*64
        x_l = self.igdn0_l(x_l)
        x_h = self.igdn0_h(x_h)

        x_l, x_h = self.deconv1(x_l, x_h) #64*64 -> 128*128
        x_l = self.igdn1_l(x_l)
        x_h = self.igdn1_h(x_h)
        
        x_l, x_h = self.deconv2(x_l, x_h) #128*128 -> 256*256 
        x_l = self.igdn2_l(x_l)
        x_h = self.igdn2_h(x_h)
        
        x_l = self.igdn1(self.dec1(x_l)) #256*256 -> 512*512
        x_h = self.igdn2(self.dec2(x_h)) #256*256 -> 512*512
        
        x = self.dec3(torch.cat((x_l, x_h), 1)) #512*512
        
        return x

class new_Compress_Synthesis_net(nn.Module):
    '''
    Compress Decode synthesis
    '''
    def __init__(self, out_channel_N=192, out_channel_M=320, outband = 4):
        super(new_Compress_Synthesis_net, self).__init__()
        
        self.dec0_l = nn.ConvTranspose2d(out_channel_M, out_channel_N, 5, stride=2, padding=2, output_padding = 1)
        self.dec0_h = nn.ConvTranspose2d(out_channel_M, out_channel_N, 5, stride=2, padding=2, output_padding = 1)
        #self.igdn0_l = GDN(out_channel_N, inverse = True)
        #self.igdn0_h = GDN(out_channel_N, inverse = True)
        
        #self.deconv1 = Dec(out_channel_N, out_channel_N)
        #self.igdn1_l = GDN(out_channel_N, inverse = True)
        #self.igdn1_h = GDN(out_channel_N, inverse = True)
        
        #self.deconv2 = Dec(out_channel_N, out_channel_N)
        #self.igdn2_l = GDN(out_channel_N, inverse = True)
        #self.igdn2_h = GDN(out_channel_N, inverse = True)
        
        #self.dec1 = nn.ConvTranspose2d(out_channel_N, out_channel_N, 5, stride=2, padding=2, output_padding = 1)
        #self.dec2 = nn.ConvTranspose2d(out_channel_N, out_channel_N, 5, stride=2, padding=2, output_padding = 1)
        #self.igdn1 = GDN(out_channel_N, inverse = True)
        #self.igdn2 = GDN(out_channel_N, inverse = True)
        
        #self.dec3 = nn.ConvTranspose2d(out_channel_N * 2, outband, 5, stride=1, padding=2, output_padding = 0)
        
    def forward(self, x_l, x_h):
        #print("new_Compress_Synthesis_net1:", torch.mean(x_l), torch.mean(x_h)) 
        x_l = self.dec0_l(x_l) #32*32 -> 64*64
        x_h = self.dec0_h(x_h) #32*32 -> 64*64
        #print("new_Compress_Synthesis_net2:", torch.mean(x_l), torch.mean(x_h)) 
        #x_l = self.igdn0_l(x_l)
        #x_h = self.igdn0_h(x_h)

        #x_l, x_h = self.deconv1(x_l, x_h)
        #x_l = self.igdn1_l(x_l)
        #x_h = self.igdn1_h(x_h)
        
        #x_l, x_h = self.deconv2(x_l, x_h) 
        #x_l = self.igdn2_l(x_l)
        #x_h = self.igdn2_h(x_h)
        
        #x_l = self.igdn1(self.dec1(x_l))
        #x_h = self.igdn2(self.dec2(x_h))
        
        #x = self.dec3(torch.cat((x_l, x_h), 1))
        
        #return x
        return x_l, x_h


class new_Compress_Decoder(nn.Module):
    def __init__(self, out_channel_N=192, out_channel_M=320, outband = 12):
        super(new_Compress_Decoder, self).__init__()
        #new impl v1
        #self.dec1_l = nn.ConvTranspose2d(200, out_channel_M, kernel_size=5, stride=1, padding=2, output_padding = 0)
        #self.dec1_h = nn.ConvTranspose2d(200, out_channel_M, kernel_size=5, stride=1, padding=2, output_padding = 0)
        #new impl v2-1 -> h
        self.dec1_l = nn.ConvTranspose2d(192, out_channel_M, kernel_size=5, stride=1, padding=2, output_padding = 0)
        self.dec1_h = nn.ConvTranspose2d(200, out_channel_M, kernel_size=5, stride=1, padding=2, output_padding = 0)
        #new impl v2-1 -> l
        #self.dec1_l = nn.ConvTranspose2d(200, out_channel_M, kernel_size=5, stride=1, padding=2, output_padding = 0)
        #self.dec1_h = nn.ConvTranspose2d(192, out_channel_M, kernel_size=5, stride=1, padding=2, output_padding = 0)
        self.igdn1_l = GDN(out_channel_M, inverse = True)
        self.igdn1_h = GDN(out_channel_M, inverse = True)
        self.dec2_l = nn.ConvTranspose2d(out_channel_M, out_channel_M, kernel_size=5, stride=1, padding=2, output_padding = 0)
        self.dec2_h = nn.ConvTranspose2d(out_channel_M, out_channel_M, kernel_size=5, stride=1, padding=2, output_padding = 0)
        self.igdn2_l = GDN(out_channel_M, inverse = True)
        self.igdn2_h = GDN(out_channel_M, inverse = True)

        
        self.deconv1 = Dec(out_channel_M, out_channel_M)
        self.igdn3_l = GDN(out_channel_M, inverse = True)
        self.igdn3_h = GDN(out_channel_M, inverse = True)
        
        self.deconv2 = Dec(out_channel_M, out_channel_M)
        self.igdn4_l = GDN(out_channel_M, inverse = True)
        self.igdn4_h = GDN(out_channel_M, inverse = True)
        
        self.dec3_l = nn.ConvTranspose2d(out_channel_M, out_channel_M, 5, stride=2, padding=2, output_padding = 1)
        self.dec3_h = nn.ConvTranspose2d(out_channel_M, out_channel_M, 5, stride=2, padding=2, output_padding = 1)
        self.igdn5_l = GDN(out_channel_M, inverse = True)
        self.igdn5_h = GDN(out_channel_M, inverse = True)
        
        self.dec3 = nn.ConvTranspose2d(out_channel_M * 2, outband, 5, stride=1, padding=2, output_padding = 0)

    def forward(self, x_l, x_h):
        #print("new_Compress_Decoder1:", torch.mean(x_l), torch.mean(x_h)) 
        x_l = self.dec1_l(x_l) #64*64 -> 64*64
        x_h = self.dec1_h(x_h)  #64*64 -> 64*64
        x_l = self.igdn1_l(x_l)
        x_h = self.igdn1_h(x_h)
        #print("new_Compress_Decoder2:", torch.mean(x_l), torch.mean(x_h)) 
        x_l = self.dec2_l(x_l) #64*64 -> 64*64
        x_h = self.dec2_h(x_h) #64*64 -> 64*64
        x_l = self.igdn2_l(x_l)
        x_h = self.igdn2_h(x_h)

#        print("new_Compress_Decoder3:", torch.mean(x_l), torch.mean(x_h)) 
        x_l, x_h = self.deconv1(x_l, x_h) #64*64 -> 128*128
        x_l = self.igdn3_l(x_l)
        x_h = self.igdn3_h(x_h)
        
#        print("new_Compress_Decoder4:", torch.mean(x_l), torch.mean(x_h)) 
        x_l, x_h = self.deconv2(x_l, x_h) #128*128 -> 256*256 
        x_l = self.igdn4_l(x_l)
        x_h = self.igdn4_h(x_h)
        
#        print("new_Compress_Decoder5:", torch.mean(x_l), torch.mean(x_h)) 
        x_l = self.igdn5_l(self.dec3_l(x_l)) #256*256 -> 512*512
        x_h = self.igdn5_h(self.dec3_h(x_h)) #256*256 -> 512*512
        
#        print("new_Compress_Decoder6:", torch.mean(x_l), torch.mean(x_h)) 
        x = self.dec3(torch.cat((x_l, x_h), 1)) #512*512
#        print("new_Compress_Decoder7:", torch.mean(x)) 

        return x


class new_Compress_Decoder_final(nn.Module):
    def __init__(self, out_channel_N=192, out_channel_M=320, outband = 12):
        super(new_Compress_Decoder_final, self).__init__()
        #new impl v2-1 -> h
        self.dec1_l = nn.ConvTranspose2d(192, out_channel_M, kernel_size=5, stride=1, padding=2, output_padding = 0)
        self.dec1_h = nn.ConvTranspose2d(192, out_channel_M, kernel_size=5, stride=1, padding=2, output_padding = 0)
        #new impl v2-1 -> l
        #self.dec1_l = nn.ConvTranspose2d(200, out_channel_M, kernel_size=5, stride=1, padding=2, output_padding = 0)
        #self.dec1_h = nn.ConvTranspose2d(192, out_channel_M, kernel_size=5, stride=1, padding=2, output_padding = 0)
        self.igdn1_l = GDN(out_channel_M, inverse = True)
        self.igdn1_h = GDN(out_channel_M, inverse = True)
        self.dec2_l = nn.ConvTranspose2d(out_channel_M, out_channel_M, kernel_size=5, stride=1, padding=2, output_padding = 0)
        self.dec2_h = nn.ConvTranspose2d(out_channel_M, out_channel_M, kernel_size=5, stride=1, padding=2, output_padding = 0)
        self.igdn2_l = GDN(out_channel_M, inverse = True)
        self.igdn2_h = GDN(out_channel_M, inverse = True)
        
        self.dec3_l = nn.ConvTranspose2d(out_channel_M, out_channel_M, 5, stride=2, padding=2, output_padding = 1)
        self.dec3_h = nn.ConvTranspose2d(out_channel_M, out_channel_M, 5, stride=2, padding=2, output_padding = 1)
        self.igdn5_l = GDN(out_channel_M, inverse = True)
        self.igdn5_h = GDN(out_channel_M, inverse = True)
        
        self.conv_out = nn.Sequential(
            nn.Conv2d(out_channel_M * 2, out_channel_M, kernel_size=3, padding=1),
            nn.GroupNorm(num_channels=out_channel_M, num_groups=20, eps=1e-6),
            nn.SiLU(),
            nn.Conv2d(out_channel_M, outband, kernel_size=3, padding=1),
        )

    def forward(self, x_l, x_h):
        x_l = self.dec1_l(x_l) #64*64 -> 64*64
        x_h = self.dec1_h(x_h)  #64*64 -> 64*64
        x_l = self.igdn1_l(x_l)
        x_h = self.igdn1_h(x_h)

        x_l = self.dec2_l(x_l) #64*64 -> 64*64
        x_h = self.dec2_h(x_h) #64*64 -> 64*64
        x_l = self.igdn2_l(x_l)
        x_h = self.igdn2_h(x_h)

        x_l = self.igdn5_l(self.dec3_l(x_l)) #256*256 -> 512*512
        x_h = self.igdn5_h(self.dec3_h(x_h)) #256*256 -> 512*512

        x = torch.cat((x_l, x_h), dim=1) #512*512
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")

        x = self.conv_out(x)
        
        return x

class Compress_Decoder(nn.Module):
    def __init__(self, out_channel_N=192, out_channel_M=320, outband = 4):
        super(Compress_Decoder, self).__init__()
        
        self.deconv_new1_l = nn.ConvTranspose2d(200, out_channel_M, kernel_size=5, stride=1, padding=2, output_padding = 0)
        self.deconv_new1_h = nn.ConvTranspose2d(200, out_channel_M, kernel_size=5, stride=1, padding=2, output_padding = 0)
        self.igdn_new1_l = GDN(320, inverse = True)
        self.igdn_new1_h = GDN(320, inverse = True)
        self.deconv_new2_l = nn.ConvTranspose2d(out_channel_M, out_channel_M, kernel_size=5, stride=1, padding=2, output_padding = 0)
        self.deconv_new2_h = nn.ConvTranspose2d(out_channel_M, out_channel_M, kernel_size=5, stride=1, padding=2, output_padding = 0)
        self.igdn_new2_l = GDN(out_channel_M, inverse = True)
        self.igdn_new2_h = GDN(320, inverse = True)

        #self.deconv_new3_l = nn.ConvTranspose2d(out_channel_M, out_channel_M, kernel_size=5, stride=2, padding=2, output_padding = 1)
        #self.deconv_new3_h = nn.ConvTranspose2d(out_channel_M, out_channel_M, kernel_size=5, stride=2, padding=2, output_padding = 1)
        #self.igdn_new3_l = GDN(out_channel_M, inverse = True)
        #self.igdn_new3_h = GDN(320, inverse = True)
        self.deconv_new3 = Dec(out_channel_M, out_channel_M)
        self.igdn_new3_l = GDN(out_channel_M, inverse = True)
        self.igdn_new3_h = GDN(out_channel_M, inverse = True)

        self.dec1 = nn.ConvTranspose2d(out_channel_M, out_channel_M, kernel_size=5, stride=2, padding=2, output_padding = 1)
        self.dec2 = nn.ConvTranspose2d(out_channel_M, out_channel_M, kernel_size=5, stride=2, padding=2, output_padding = 1)
        self.igdn1 = GDN(out_channel_M, inverse = True)
        self.igdn2 = GDN(out_channel_M, inverse = True)
        self.dec3 = nn.ConvTranspose2d(out_channel_M*2, outband, kernel_size=5, stride=2, padding=2, output_padding = 1)

        
        
    def forward(self, x_l, x_h):
        print("******************************************************")
        print(x_l.mean().item(), x_h.mean().item(), x_l.std().item(), x_h.std().item())
        x_l = self.igdn_new1_l(self.deconv_new1_l(x_l))
        x_h = self.igdn_new1_h(self.deconv_new1_h(x_h))
        print(x_l.mean().item(), x_h.mean().item(), x_l.std().item(), x_h.std().item())
        x_l = self.igdn_new2_l(self.deconv_new2_l(x_l))
        x_h = self.igdn_new2_h(self.deconv_new2_h(x_h))
        print(x_l.mean().item(), x_h.mean().item(), x_l.std().item(), x_h.std().item())

        #add the 3rd upsample 2x
        #x_l = self.igdn_new3_l(self.deconv_new3_l(x_l))
        #x_h = self.igdn_new3_h(self.deconv_new3_h(x_h))
        x_l, x_h = self.deconv_new3(x_l, x_h)
        x_l = self.igdn_new3_l(x_l)
        x_h = self.igdn_new3_h(x_h)
        #add the 3rd upsample 2x
        print(x_l.mean().item(), x_h.mean().item(), x_l.std().item(), x_h.std().item())


        x_l = self.igdn1(self.dec1(x_l))
        x_h = self.igdn2(self.dec2(x_h))
        print(x_l.mean().item(), x_h.mean().item(), x_l.std().item(), x_h.std().item())
        
        x = self.dec3(torch.cat((x_l, x_h), 1))
        print(x.mean().item(), x.std().item())
        print("******************************************************")
        return x


class Analysis_prior_net(nn.Module):
    '''
    Analysis prior net
    '''
    def __init__(self, out_channel_N=192, out_channel_M=320):
        super(Analysis_prior_net, self).__init__()
        
        self.enc1 = Enc(out_channel_M, out_channel_N)   
        self.relu1 = nn.LeakyReLU()
        self.relu2 = nn.LeakyReLU()
        self.enc2 = Enc(out_channel_N, out_channel_N)
        
    def forward(self, x_l, x_h):
        
        x_l = torch.abs(x_l)
        x_h = torch.abs(x_h)
        
        x_l, x_h = self.enc1(x_l, x_h)
        
        x_l = self.relu1(x_l)
        x_h = self.relu2(x_h)
        
        x_l, x_h = self.enc2(x_l, x_h)
        return  x_l, x_h
    
    

class Synthesis_prior_net(nn.Module):
    '''
    Decode synthesis prior
    '''
    def __init__(self, out_channel_N=192, out_channel_M=320):
        super(Synthesis_prior_net, self).__init__()
        
        self.deconv1 = Dec(out_channel_N, out_channel_N)
        self.relu1 = nn.LeakyReLU()
        self.relu2 = nn.LeakyReLU()
        self.deconv2 = Dec(out_channel_N, out_channel_M)
                        
    def forward(self, x_l, x_h):
        
        x_l, x_h = self.deconv1(x_l, x_h)
        x_l = self.relu1(x_l)
        x_h = self.relu2(x_h)
        x_l, x_h = self.deconv2(x_l, x_h)         
        
        return  x_l, x_h


def nonlinearity(x):
    # swish
    return x*torch.sigmoid(x)

def Normalize(in_channels, num_groups=32):
    return torch.nn.GroupNorm(num_groups=num_groups, num_channels=in_channels, eps=1e-6, affine=True)

class Downsample(nn.Module):
    def __init__(self, in_channels, with_conv):
        super().__init__()
        self.with_conv = with_conv
        if self.with_conv:
            # no asymmetric padding in torch conv, must do it ourselves
            self.conv = torch.nn.Conv2d(in_channels,
                                        in_channels,
                                        kernel_size=3,
                                        stride=2,
                                        padding=0)

    def forward(self, x):
        if self.with_conv:
            pad = (0,1,0,1)
            x = torch.nn.functional.pad(x, pad, mode="constant", value=0)
            x = self.conv(x)
        else:
            x = torch.nn.functional.avg_pool2d(x, kernel_size=2, stride=2)
        return x


class ResnetBlock(nn.Module):
    def __init__(self, *, in_channels, out_channels=None, conv_shortcut=False,
                 dropout, temb_channels=512):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut

        self.norm1 = Normalize(in_channels)
        self.conv1 = torch.nn.Conv2d(in_channels,
                                     out_channels,
                                     kernel_size=3,
                                     stride=1,
                                     padding=1)
        if temb_channels > 0:
            self.temb_proj = torch.nn.Linear(temb_channels,
                                             out_channels)
        self.norm2 = Normalize(out_channels)
        self.dropout = torch.nn.Dropout(dropout)
        self.conv2 = torch.nn.Conv2d(out_channels,
                                     out_channels,
                                     kernel_size=3,
                                     stride=1,
                                     padding=1)
        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                self.conv_shortcut = torch.nn.Conv2d(in_channels,
                                                     out_channels,
                                                     kernel_size=3,
                                                     stride=1,
                                                     padding=1)
            else:
                self.nin_shortcut = torch.nn.Conv2d(in_channels,
                                                    out_channels,
                                                    kernel_size=1,
                                                    stride=1,
                                                    padding=0)

    def forward(self, x, temb):
        h = x
        h = self.norm1(h)
        h = nonlinearity(h)
        h = self.conv1(h)

        if temb is not None:
            h = h + self.temb_proj(nonlinearity(temb))[:,:,None,None]

        h = self.norm2(h)
        h = nonlinearity(h)
        h = self.dropout(h)
        h = self.conv2(h)

        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                x = self.conv_shortcut(x)
            else:
                x = self.nin_shortcut(x)

        return x+h
class AttnBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

        self.norm = Normalize(in_channels)
        self.q = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.k = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.v = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.proj_out = torch.nn.Conv2d(in_channels,
                                        in_channels,
                                        kernel_size=1,
                                        stride=1,
                                        padding=0)


    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        # compute attention
        b,c,h,w = q.shape
        q = q.reshape(b,c,h*w)
        q = q.permute(0,2,1)   # b,hw,c
        k = k.reshape(b,c,h*w) # b,c,hw
        w_ = torch.bmm(q,k)     # b,hw,hw    w[b,i,j]=sum_c q[b,i,c]k[b,c,j]
        w_ = w_ * (int(c)**(-0.5))
        w_ = torch.nn.functional.softmax(w_, dim=2)

        # attend to values
        v = v.reshape(b,c,h*w)
        w_ = w_.permute(0,2,1)   # b,hw,hw (first hw of k, second of q)
        h_ = torch.bmm(v,w_)     # b, c,hw (hw of q) h_[b,c,j] = sum_i v[b,c,i] w_[b,i,j]
        h_ = h_.reshape(b,c,h,w)

        h_ = self.proj_out(h_)

        return x+h_


def make_attn(in_channels, attn_type="vanilla"):
    assert attn_type in ["vanilla", "linear", "none"], f'attn_type {attn_type} unknown'
    print(f"making attention of type '{attn_type}' with {in_channels} in_channels")
    if attn_type == "vanilla":
        return AttnBlock(in_channels)
    elif attn_type == "none":
        return nn.Identity(in_channels)
    else:
        return LinAttnBlock(in_channels)


class EQVAE_Encoder(nn.Module):
    def __init__(self, *, ch, out_ch, ch_mult=(1,2,4,8), num_res_blocks,
                 attn_resolutions, dropout=0.0, resamp_with_conv=True, in_channels,
                 resolution, z_channels, double_z=True, use_linear_attn=False, attn_type="vanilla",
                 **ignore_kwargs):
        super().__init__()
        if use_linear_attn: attn_type = "linear"
        self.ch = ch
        self.temb_ch = 0
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels

        # downsampling
        self.conv_in = torch.nn.Conv2d(in_channels,
                                       self.ch,
                                       kernel_size=3,
                                       stride=1,
                                       padding=1)

        curr_res = resolution
        in_ch_mult = (1,)+tuple(ch_mult)
        self.in_ch_mult = in_ch_mult
        self.down = nn.ModuleList()
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch*in_ch_mult[i_level]
            block_out = ch*ch_mult[i_level]
            for i_block in range(self.num_res_blocks):
                block.append(ResnetBlock(in_channels=block_in,
                                         out_channels=block_out,
                                         temb_channels=self.temb_ch,
                                         dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(make_attn(block_in, attn_type=attn_type))
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions-1:
                down.downsample = Downsample(block_in, resamp_with_conv)
                curr_res = curr_res // 2
            self.down.append(down)

        # middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout)
        self.mid.attn_1 = make_attn(block_in, attn_type=attn_type)
        self.mid.block_2 = ResnetBlock(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout)

        # end
        self.norm_out = Normalize(block_in)
        self.conv_out = torch.nn.Conv2d(block_in,
                                        2*z_channels if double_z else z_channels,
                                        kernel_size=3,
                                        stride=1,
                                        padding=1)

    def forward(self, x):
        # timestep embedding
        temb = None

        # downsampling
        hs = [self.conv_in(x)]
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1], temb)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
                hs.append(h)
            if i_level != self.num_resolutions-1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        # middle
        h = hs[-1]
        h = self.mid.block_1(h, temb)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h, temb)

        # end
        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        return h

class new_Analysis_net_final(nn.Module):
    '''
    Analysis net
    '''
    def __init__(self, out_channel_N=192, out_channel_M=320, inpband = 4, num_groups = 32):
        super(new_Analysis_net_final, self).__init__()
        
        self.conv = nn.Conv2d(inpband, out_channel_N, 5, 1, padding = 2)
        self.gdn = GDN(out_channel_N)
        
        self.first_conv_l = nn.Conv2d(out_channel_N, out_channel_N, 5, 2, padding = 2)
        self.first_conv_h = nn.Conv2d(out_channel_N, out_channel_N, 5, 2, padding = 2)
        self.gdn1 = GDN(out_channel_N)
        self.gdn2 = GDN(out_channel_N)
                
        self.enc1 = Enc(out_channel_N, out_channel_N)   
        self.gdn3_l = GDN(out_channel_N)
        self.gdn3_h = GDN(out_channel_N)

        # self.enc2 = Enc(out_channel_N, out_channel_N)
        # self.gdn4_l = GDN(out_channel_N)
        # self.gdn4_h = GDN(out_channel_N)

        self.second_conv_l = nn.Conv2d(out_channel_N, out_channel_M, 5, 2, padding = 2)
        self.second_conv_h = nn.Conv2d(out_channel_N, out_channel_M, 5, 2, padding = 2)
        self.gn_l = nn.GroupNorm(num_groups=num_groups, num_channels=out_channel_M, eps=1e-6)
        self.gn_h = nn.GroupNorm(num_groups=num_groups, num_channels=out_channel_M, eps=1e-6)
        
    def forward(self, x):
        #print("new_Analysis_net1: xmean/std/max/min", torch.mean(x), torch.std(x), torch.max(x), torch.min(x)) 
        x = self.gdn(self.conv(x))
        l = self.gdn1(self.first_conv_l(x))
        h = self.gdn2(self.first_conv_h(x))

        x_l, x_h = self.enc1(l, h)
        x_l = self.gdn3_l(x_l)
        x_h = self.gdn3_h(x_h)

        # x_l, x_h = self.enc2(x_l, x_h)
        # x_l = self.gdn4_l(x_l)
        # x_h = self.gdn4_h(x_h)

        x_l = self.second_conv_l(x_l)
        x_l = self.gn_l(x_l)
        x_h = self.second_conv_h(x_h)
        x_h = self.gn_h(x_h)

        return x_l, x_h

class new_Compress_Synthesis_net_final(nn.Module):
    '''
    Compress Decode synthesis
    '''
    def __init__(self, out_channel_N=192, out_channel_M=320, outband = 4, num_groups=32):
        super(new_Compress_Synthesis_net_final, self).__init__()
        
        # self.dec0_l = nn.ConvTranspose2d(out_channel_M, out_channel_N, 5, stride=2, padding=2, output_padding = 1)
        # self.dec0_h = nn.ConvTranspose2d(out_channel_M, out_channel_N, 5, stride=2, padding=2, output_padding = 1)
        self.dec0_h = nn.Conv2d(out_channel_M, out_channel_N, kernel_size=3, padding=1)
        self.dec0_l = nn.Conv2d(out_channel_M, out_channel_N, kernel_size=3, padding=1)
        # self.norm_l = RMSNorm(out_channel_M, eps=1e-6)
        # self.norm_h = RMSNorm(out_channel_M, eps=1e-6)

        
    def forward(self, x_l, x_h):
        # x_l = self.norm_l(x_l.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        # x_h = self.norm_h(x_h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        x_l = F.interpolate(x_l, scale_factor=2.0, mode="nearest")
        x_h = F.interpolate(x_h, scale_factor=2.0, mode="nearest")

        x_l = self.dec0_l(x_l)
        x_h = self.dec0_h(x_h)

        return x_l, x_h

class DownSampler(nn.Module): 
    def __init__(self, in_c, out_c):
        super().__init__()

        self.norm = RMSNorm(in_c, eps=1e-6)
        self.conv_act = nn.SiLU()
        self.conv = nn.Conv2d(
            in_c,
            out_c,
            kernel_size=3,
            stride=2,
            padding=1,
        )

    def forward(self, x):
        x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.conv_act(self.conv(x))

class DownEncoder(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        
        self.conv_in = nn.Conv2d(
            in_c,
            32,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.down = nn.Sequential(
            DownSampler(32, 32 * 2),
            DownSampler(32 * 2, 32 * 4),
            DownSampler(32 * 4, 32 * 8),
        )
        self.conv_out = nn.Conv2d(
            32 * 8,
            out_c,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.conv_act = nn.SiLU()
        self.conv_norm_out = nn.GroupNorm(num_channels=32 * 8, num_groups=8, eps=1e-6)
    
    def forward(self, x):
        x = self.conv_in(x)
        x = self.down(x)
        x = self.conv_norm_out(x)
        x = self.conv_act(x)
        x = self.conv_out(x)
        return x

class UpSampler(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        
        self.norm = RMSNorm(in_c, eps=1e-6)
        self.conv_act = nn.SiLU()
        self.conv = nn.Conv2d(
            in_c, out_c, kernel_size=3, stride=1, padding=1,
        )

    def forward(self, x):
        x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv_act(self.conv(x))


class UpDecoder(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        
        self.conv_in = nn.Conv2d(
            in_c,
            32 * 8,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.up = nn.Sequential(
            UpSampler(32 * 8, 32 * 4),
            UpSampler(32 * 4, 32 * 2),
            UpSampler(32 * 2, 32),
        )
        self.conv_out = nn.Conv2d(
            32,
            out_c,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.conv_norm_out = nn.GroupNorm(num_channels=32 * 8, num_groups=8, eps=1e-6)
    
    def forward(self, x):
        x = self.conv_in(x)
        x = self.conv_norm_out(x)
        x = self.up(x)
        x = self.conv_out(x)
        return x


class GlobalLocalFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.compress_conv = nn.Conv2d(channels * 2, channels, kernel_size=1)
        self.attention_gate = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 2, channels, kernel_size=1),
            nn.Sigmoid()
        )
        self.refine_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x_local, x_global):
        combined = torch.cat([x_local, x_global], dim=1)   # [N, 2C, h, w]
        fused_raw = self.compress_conv(combined)           # [N, C,  h, w]
        gate = self.attention_gate(fused_raw)              # [N, C,  h, w]
        out = x_local + gate * (fused_raw - x_local)       # residual gated fusion
        return self.refine_conv(out)                       # [N, C,  h, w]


class CompNet_TimeBatch_SPIM_final(nn.Module):
    def __init__(self, out_channel_N=128, out_channel_M=192, lamb=2048, band=12, use_gaussian_bpp: bool = False, grid_dim=4, p_eq_total: float = 0.6, eq_angle_pool=(0,0,0,1,2,3)):       
        super(CompNet_TimeBatch_SPIM_final, self).__init__()
        self.p_eq_total = float(p_eq_total)
        self.eq_angle_pool = tuple(eq_angle_pool)

        self.pre_encoder = DownEncoder(in_c=band, out_c=16)
        self.post_decoder = UpDecoder(in_c=32, out_c=band)

        self.comp_Encoder = EQVAE_Encoder(
            ch=out_channel_N,
            out_ch=band,
            ch_mult=(1, 2, 4, 4),
            num_res_blocks=2,
            attn_resolutions=[],
            dropout=0.0,
            resamp_with_conv=True,
            in_channels=12,
            resolution=512,
            z_channels=16,
            double_z=True,
        )

        self.Encoder = new_Analysis_net_final(out_channel_N = out_channel_N, out_channel_M = out_channel_M, inpband = 16)

        self.comp_Decoder = new_Compress_Synthesis_net_final(out_channel_N = out_channel_N, out_channel_M = out_channel_M, outband = out_channel_N)
        
        self.Decoder = new_Compress_Decoder_final(out_channel_N = out_channel_N, out_channel_M = out_channel_M, outband = 16)
        self.fuse_features_xh = nn.Conv2d(8 * out_channel_M, out_channel_M, kernel_size=1)
        self.fuse_features_zh = nn.Conv2d(8 * out_channel_N, out_channel_N, kernel_size=1)
        self.fuse_mean = nn.Conv2d(8 * out_channel_M, out_channel_M, kernel_size=1)
        self.fuse_sigma = nn.Conv2d(8 * out_channel_M, out_channel_M, kernel_size=1)
        self.fuse_prob = nn.Conv2d(8 * out_channel_M, out_channel_M, kernel_size=1)
        self.grid_dim = grid_dim

        self.spim_layer_l = spim(
            embed_dims=out_channel_M, 
            num_heads=4,
            feedforward_channels=4 * out_channel_M,
            drop_path_rate=0.1,
            norm_cfg=dict(type='LN'),
            batch_first=False
        )
        
        self.spim_fusion_l = GlobalLocalFusion(out_channel_M)

        self.priorEncoder = Analysis_prior_net(out_channel_N = out_channel_N, out_channel_M = out_channel_M)
        self.priorDecoder = Synthesis_prior_net(out_channel_N = out_channel_N, out_channel_M = out_channel_M)        
        
        self.bitEstimator_z = BitEstimator(out_channel_N) 
        self.bitEstimator_h = BitEstimator(out_channel_N) 
        
        self.entropy = DualGMMEntropy(out_channel_M)
        self.out_channel_N = out_channel_N
        self.out_channel_M = out_channel_M
        # bpp 计算模式：False 使用原始 GMM（Laplace mixture），True 使用类似 GaussianConditional 的高斯近似
        self.use_gaussian_bpp = use_gaussian_bpp
        
        self.lamb = lamb
        self.iwt = IWT()
        self.dwt = DWT()

        self.quant_conv_l = torch.nn.Conv2d(2*16, 2*16, 1)
        self.mse = nn.MSELoss(reduction='mean')

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight.data, mode='fan_out')   
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight.data, mode='fan_out')   

    def _chunked_forward(self, module, *inputs, chunks=2, use_checkpoint=None): 
        if use_checkpoint is None:
            use_checkpoint = self.training
        chunked_inputs = [torch.chunk(inp, chunks, dim=0) for inp in inputs]
        outputs = []
        
        for i in range(len(chunked_inputs[0])):
            chunk_args = [c[i] for c in chunked_inputs]
            
            if use_checkpoint:
                # 训练模式：节省显存的核心
                out = checkpoint(module, *chunk_args, use_reentrant=False)
            else:
                # 验证模式：不计算梯度，但通过切块降低峰值显存
                with torch.no_grad():
                    out = module(*chunk_args)
            outputs.append(out)
            
        # 拼接结果
        if isinstance(outputs[0], tuple):
            cat_outs = []
            for j in range(len(outputs[0])):
                cat_outs.append(torch.cat([out[j] for out in outputs], dim=0))
            return tuple(cat_outs)
        else:
            return torch.cat(outputs, dim=0)

    def _spatial_merge_interaction(self, y, spim_module, chunks=8):
        """[SPIM 通用交互函数：强制切块执行]"""
        y_local_big = rearrange(y, '(b gh gw) c h w -> b c (gh h) (gw w)', 
                                gh=self.grid_dim, gw=self.grid_dim)
        b_real, c, h_big, w_big = y_local_big.shape
        y_flat_local = rearrange(y_local_big, 'b c h w -> (h w) b c').contiguous()

        chunked_y = torch.chunk(y_flat_local, chunks, dim=1)
        outputs = []
        for y_chunk in chunked_y:
            if self.training:
                out_chunk = checkpoint(spim_module, y_chunk, use_reentrant=False)
            else:
                with torch.no_grad():
                    out_chunk = spim_module(y_chunk)
            outputs.append(out_chunk)
        y_flat_local_out = torch.cat(outputs, dim=1)

        y_local_big_out = rearrange(y_flat_local_out, '(h w) b c -> b c h w', h=h_big, w=w_big)
        y_small = rearrange(y_local_big_out, 'b c (gh h) (gw w) -> (b gh gw) c h w', 
                            gh=self.grid_dim, gw=self.grid_dim)
        return y_small

    def _forward_comp_z_block(self, x):
        with torch.no_grad():
            comp_z_raw = self.comp_Encoder(x)              # [B,32,Hc,Wc]
            comp_z_raw = self.quant_conv_l(comp_z_raw)
            pre_posterior = DiagonalGaussianDistribution(comp_z_raw)
            z_pre = pre_posterior.sample()                 # [B,16,Hc,Wc]
            return z_pre

    def forward(self, input_image):
        
        batch_size, time_num, _, _, _ = input_image.size()
        # print("input_image.shape", input_image.shape) 
        device = torch.device("cuda" if input_image.is_cuda else "cpu")

        quant_noise_z = torch.zeros(input_image.size(0), self.out_channel_N, 
                                    input_image.size(4) // 64 // 4, 
                                    input_image.size(4) // 64 // 4).to(device)
        
        quant_noise_z1 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z2 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z3 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z4 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z5 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z6 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z7 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z8 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_x = torch.zeros(input_image.size(0), self.out_channel_M, input_image.size(4) // 16 // 4,
                                    input_image.size(4) // 16 // 4).to(device)
        quant_noise_x1 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x), -0.5, 0.5)
        quant_noise_x2 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x), -0.5, 0.5)
        quant_noise_x3 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x), -0.5, 0.5)
        quant_noise_x4 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x), -0.5, 0.5)
        quant_noise_x5 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x), -0.5, 0.5)
        quant_noise_x6 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x), -0.5, 0.5)
        quant_noise_x7 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x), -0.5, 0.5)
        quant_noise_x8 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x), -0.5, 0.5)
        quant_noise_z_h = torch.zeros(input_image.size(0), self.out_channel_N, 
                                    input_image.size(4) // 64 // 4, 
                                    input_image.size(4) // 64 // 4).to(device)
        
        quant_noise_z_h = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z_h), -0.5, 0.5)
        
        quant_noise_x_h = torch.zeros(input_image.size(0), self.out_channel_M, input_image.size(4) // 16 // 4,
                                    input_image.size(4) // 16 // 4).to(device)
        quant_noise_x_h = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x_h), -0.5, 0.5)


        B, T, C, H, W = input_image.shape
        input_folded = input_image.reshape(B * T, C, H, W)

        mid_feature = self.pre_encoder(input_folded)
        
        # 1. Encoder 切块 (验证时也生效)
        x_l_folded, x_h_folded = self._chunked_forward(self.Encoder, mid_feature, chunks=4)
        
        x_l_all = x_l_folded.view(B, T, -1, x_l_folded.size(2), x_l_folded.size(3))
        x_h_all = x_h_folded.view(B, T, -1, x_h_folded.size(2), x_h_folded.size(3))
        
        x_l_for_spim = x_l_all.permute(1, 0, 2, 3, 4).contiguous()  # [T, P, C, h, w]
        x_l_folded_for_spim = x_l_for_spim.view(T * B, -1, x_l_all.size(3), x_l_all.size(4))  # [(T*P), C, h, w]

        x_l_folded_spim = self._spatial_merge_interaction(x_l_folded_for_spim, self.spim_layer_l, chunks=16)

        # gated fusion 必须用同样的顺序（否则又错配）
        x_l_folded_fused = self._chunked_forward(
            self.spim_fusion_l,
            x_l_folded_for_spim,
            x_l_folded_spim,
            chunks=16
        )

        x_l_all_spim = x_l_folded_fused.view(T, B, -1, x_l_folded_fused.size(2), x_l_folded_fused.size(3)) \
                                    .permute(1, 0, 2, 3, 4).contiguous()
        

        (x_l1, x_l2, x_l3, x_l4, x_l5, x_l6, x_l7, x_l8) = torch.unbind(x_l_all_spim, dim=1)
        (x_h1, x_h2, x_h3, x_h4, x_h5, x_h6, x_h7, x_h8) = torch.unbind(x_h_all, dim=1)

        x_h = self.fuse_features_xh(torch.cat([x_h1, x_h2, x_h3, x_h4, x_h5, x_h6, x_h7, x_h8], dim=1))
        
        z_l1, z_h1 = self.priorEncoder(x_l1, x_h)
        z_l2, z_h2 = self.priorEncoder(x_l2, x_h)
        z_l3, z_h3 = self.priorEncoder(x_l3, x_h)
        z_l4, z_h4 = self.priorEncoder(x_l4, x_h)
        z_l5, z_h5 = self.priorEncoder(x_l5, x_h)
        z_l6, z_h6 = self.priorEncoder(x_l6, x_h)
        z_l7, z_h7 = self.priorEncoder(x_l7, x_h)
        z_l8, z_h8 = self.priorEncoder(x_l8, x_h)
        z_h = self.fuse_features_zh(torch.cat([z_h1, z_h2, z_h3, z_h4, z_h5, z_h6, z_h7, z_h8], dim=1))
        
        if self.training:
            compressed_x_l1 = x_l1 + quant_noise_x1
            compressed_x_l2 = x_l2 + quant_noise_x2
            compressed_x_l3 = x_l3 + quant_noise_x3
            compressed_x_l4 = x_l4 + quant_noise_x4
            compressed_x_l5 = x_l5 + quant_noise_x5
            compressed_x_l6 = x_l6 + quant_noise_x6
            compressed_x_l7 = x_l7 + quant_noise_x7
            compressed_x_l8 = x_l8 + quant_noise_x8
            compressed_z_l1 = z_l1 + quant_noise_z1
            compressed_z_l2 = z_l2 + quant_noise_z2
            compressed_z_l3 = z_l3 + quant_noise_z3
            compressed_z_l4 = z_l4 + quant_noise_z4
            compressed_z_l5 = z_l5 + quant_noise_z5
            compressed_z_l6 = z_l6 + quant_noise_z6
            compressed_z_l7 = z_l7 + quant_noise_z7
            compressed_z_l8 = z_l8 + quant_noise_z8
            
            compressed_z_h = z_h + quant_noise_z_h
            compressed_x_h = x_h + quant_noise_x_h

            
        else:
            compressed_x_l1 = torch.round(x_l1)
            compressed_x_l2 = torch.round(x_l2)
            compressed_x_l3 = torch.round(x_l3)
            compressed_x_l4 = torch.round(x_l4)
            compressed_x_l5 = torch.round(x_l5)
            compressed_x_l6 = torch.round(x_l6)
            compressed_x_l7 = torch.round(x_l7)
            compressed_x_l8 = torch.round(x_l8)
            compressed_z_l1 = torch.round(z_l1)
            compressed_z_l2 = torch.round(z_l2)
            compressed_z_l3 = torch.round(z_l3)
            compressed_z_l4 = torch.round(z_l4)
            compressed_z_l5 = torch.round(z_l5)
            compressed_z_l6 = torch.round(z_l6)
            compressed_z_l7 = torch.round(z_l7)
            compressed_z_l8 = torch.round(z_l8)
            
            compressed_z_h = torch.round(z_h)

            compressed_x_h = torch.round(x_h)


        z_hat_l1, z_hat_h1 = self.priorDecoder(z_l1, z_h)
        z_hat_l2, z_hat_h2 = self.priorDecoder(z_l2, z_h)
        z_hat_l3, z_hat_h3 = self.priorDecoder(z_l3, z_h)
        z_hat_l4, z_hat_h4 = self.priorDecoder(z_l4, z_h)
        z_hat_l5, z_hat_h5 = self.priorDecoder(z_l5, z_h)
        z_hat_l6, z_hat_h6 = self.priorDecoder(z_l6, z_h)
        z_hat_l7, z_hat_h7 = self.priorDecoder(z_l7, z_h)
        z_hat_l8, z_hat_h8 = self.priorDecoder(z_l8, z_h)

      
        [mean_l1, sigma_l1, prob_l1], [mean_h1, sigma_h1, prob_h1] = self.entropy(
            z_hat_l1, z_hat_h1, compressed_x_l1, compressed_x_h
        )
        [mean_l2, sigma_l2, prob_l2], [mean_h2, sigma_h2, prob_h2] = self.entropy(
            z_hat_l2, z_hat_h2, compressed_x_l2, compressed_x_h
        )
        [mean_l3, sigma_l3, prob_l3], [mean_h3, sigma_h3, prob_h3] = self.entropy(
            z_hat_l3, z_hat_h3, compressed_x_l3, compressed_x_h
        )
        [mean_l4, sigma_l4, prob_l4], [mean_h4, sigma_h4, prob_h4] = self.entropy(
            z_hat_l4, z_hat_h4, compressed_x_l4, compressed_x_h
        )
        [mean_l5, sigma_l5, prob_l5], [mean_h5, sigma_h5, prob_h5] = self.entropy(
            z_hat_l5, z_hat_h5, compressed_x_l5, compressed_x_h
        )
        [mean_l6, sigma_l6, prob_l6], [mean_h6, sigma_h6, prob_h6] = self.entropy(
            z_hat_l6, z_hat_h6, compressed_x_l6, compressed_x_h
        )
        [mean_l7, sigma_l7, prob_l7], [mean_h7, sigma_h7, prob_h7] = self.entropy(
            z_hat_l7, z_hat_h7, compressed_x_l7, compressed_x_h
        )
        [mean_l8, sigma_l8, prob_l8], [mean_h8, sigma_h8, prob_h8] = self.entropy(
            z_hat_l8, z_hat_h8, compressed_x_l8, compressed_x_h
        )
        
        mean_h = (mean_h1 + mean_h2 + mean_h3 + mean_h4 + mean_h5 + mean_h6 + mean_h7 + mean_h8) / 8
        sigma_h = (sigma_h1 + sigma_h2 + sigma_h3 + sigma_h4 + sigma_h5 + sigma_h6 + sigma_h7 + sigma_h8) / 8
        prob_h = (prob_h1 + prob_h2 + prob_h3 + prob_h4 + prob_h5 + prob_h6 + prob_h7 + prob_h8) / 8
       
        comp_x_l_all = torch.stack([
            compressed_x_l1, compressed_x_l2, compressed_x_l3, compressed_x_l4,
            compressed_x_l5, compressed_x_l6, compressed_x_l7, compressed_x_l8
        ], dim=1)
        
        comp_x_h_all = x_h.unsqueeze(1).expand(-1, 8, -1, -1, -1)
        
        comp_x_l_folded = comp_x_l_all.reshape(B * T, -1, x_l1.size(2), x_l1.size(3))
        comp_x_h_folded = comp_x_h_all.reshape(B * T, -1, x_h.size(2), x_h.size(3))

        sate_com_l_folded, sate_com_h_folded = self._chunked_forward(
            self.comp_Decoder, comp_x_l_folded, comp_x_h_folded, chunks=16)

        # 5. 完美展开回原维度 -> [B, 8, C, H, W]
        sate_com_l_all = sate_com_l_folded.view(B, T, -1, sate_com_l_folded.size(2), sate_com_l_folded.size(3))
        sate_com_h_all = sate_com_h_folded.view(B, T, -1, sate_com_h_folded.size(2), sate_com_h_folded.size(3))

        # 6. 解包回原来的独立变量 (为了无缝兼容你下游现有的代码)
        (sate_com_l1, sate_com_l2, sate_com_l3, sate_com_l4, 
         sate_com_l5, sate_com_l6, sate_com_l7, sate_com_l8) = torch.unbind(sate_com_l_all, dim=1)
        
        (sate_com_h1, sate_com_h2, sate_com_h3, sate_com_h4, 
         sate_com_h5, sate_com_h6, sate_com_h7, sate_com_h8) = torch.unbind(sate_com_h_all, dim=1)

        dec_z_folded = self._chunked_forward(self._forward_comp_z_block, input_folded, chunks=16, use_checkpoint=False)
        dec_z_all = dec_z_folded.view(B, T, -1, dec_z_folded.size(2), dec_z_folded.size(3))
    
        dec_z_h1 = sate_com_h1
        dec_z_h2 = sate_com_h2
        dec_z_h3 = sate_com_h3
        dec_z_h4 = sate_com_h4
        dec_z_h5 = sate_com_h5
        dec_z_h6 = sate_com_h6
        dec_z_h7 = sate_com_h7
        dec_z_h8 = sate_com_h8        
    
        sate_com_l_all = torch.stack([sate_com_l1, sate_com_l2, sate_com_l3, sate_com_l4, 
                                      sate_com_l5, sate_com_l6, sate_com_l7, sate_com_l8], dim=1)
        dec_z_h_all = torch.stack([dec_z_h1, dec_z_h2, dec_z_h3, dec_z_h4, 
                                   dec_z_h5, dec_z_h6, dec_z_h7, dec_z_h8], dim=1)

        B, T, C_l, H_l, W_l = sate_com_l_all.shape
        _, _, C_h, H_h, W_h = dec_z_h_all.shape

        
        sate_com_l_folded = sate_com_l_all.view(B * T, C_l, H_l, W_l)
        dec_z_h_folded = dec_z_h_all.view(B * T, C_h, H_h, W_h)

        mid_hl_out = self._chunked_forward(self.Decoder, sate_com_l_folded, dec_z_h_folded, chunks=16)
        
        mid_hl_out_list = mid_hl_out.view(B, T, -1, mid_hl_out.shape[-2], mid_hl_out.shape[-1]).unbind(dim=1)
        
        recon_image = []
        for mid_hl in mid_hl_out_list:
            recon_image.append(self.post_decoder(mid_hl))
        
        recon_image = torch.stack(recon_image, dim=1)

        mse_loss = (self.lamb * 2 * torch.mean((recon_image - input_image).pow(2))) / (8)
        
        clipped_recon_image = recon_image 
        im_shape = input_image.size()

        # 原始 GMM（Laplace mixture）bpp 估计
        def feature_probs_based_GMM(feature, means, sigmas, weights):
            mean1 = torch.squeeze(means[:, :, :, :, 0])
            mean2 = torch.squeeze(means[:, :, :, :, 1])
            mean3 = torch.squeeze(means[:, :, :, :, 2])
            sigma1 = torch.squeeze(sigmas[:, :, :, :, 0])
            sigma2 = torch.squeeze(sigmas[:, :, :, :, 1])
            sigma3 = torch.squeeze(sigmas[:, :, :, :, 2])

            weight1, weight2, weight3 = torch.squeeze(weights[:, :, :, :, 0]), torch.squeeze(weights[:, :, :, :, 1]), torch.squeeze(weights[:, :, :, :, 2])
            sigma1, sigma2, sigma3 = sigma1.clamp(1e-10, 1e10), sigma2.clamp(1e-10, 1e10), sigma3.clamp(1e-10, 1e10)
            gaussian1 = torch.distributions.laplace.Laplace(mean1, sigma1)
            gaussian2 = torch.distributions.laplace.Laplace(mean2, sigma2)
            gaussian3 = torch.distributions.laplace.Laplace(mean3, sigma3)
            prob1 = gaussian1.cdf(feature + 0.5) - gaussian1.cdf(feature - 0.5)
            prob2 = gaussian2.cdf(feature + 0.5) - gaussian2.cdf(feature - 0.5)
            prob3 = gaussian3.cdf(feature + 0.5) - gaussian3.cdf(feature - 0.5)

            probs = weight1 * prob1 + weight2 * prob2 + weight3 * prob3
            total_bits = torch.sum(torch.clamp(-1.0 * torch.log(probs + 1e-10) / math.log(2.0), 0, 50))
            return total_bits, probs

        def feature_probs_based_Gaussian_from_mixture(feature, means, sigmas, weights):
            # 有效均值 mu_eff = sum_k w_k * mu_k
            mu_eff = torch.sum(weights * means, dim=-1)
            # 二阶矩 E[x^2] ≈ sum_k w_k * (sigma_k^2 + mu_k^2)
            second_moment = torch.sum(weights * (sigmas ** 2 + means ** 2), dim=-1)
            var_eff = (second_moment - mu_eff ** 2).clamp(1e-10, 1e10)
            sigma_eff = torch.sqrt(var_eff)

            gaussian = torch.distributions.normal.Normal(mu_eff, sigma_eff)
            prob = gaussian.cdf(feature + 0.5) - gaussian.cdf(feature - 0.5)
            total_bits = torch.sum(
                torch.clamp(-1.0 * torch.log(prob + 1e-10) / math.log(2.0), 0, 50)
            )
            return total_bits, prob
        
        def iclr18_estimate_bits_z(z):
            prob = self.bitEstimator_z(z + 0.5) - self.bitEstimator_z(z - 0.5)
            total_bits = torch.sum(torch.clamp(-1.0 * torch.log(prob + 1e-10) / math.log(2.0), 0, 50))
            return total_bits, prob
        def iclr18_estimate_bits_h(z):
            prob = self.bitEstimator_h(z + 0.5) - self.bitEstimator_h(z - 0.5)
            total_bits = torch.sum(torch.clamp(-1.0 * torch.log(prob + 1e-10) / math.log(2.0), 0, 50))
            return total_bits, prob
        
        # 根据标志选择 GMM（Laplace 混合）或高斯近似分支
        if self.use_gaussian_bpp:
            total_bits_l, _ = feature_probs_based_Gaussian_from_mixture(
                compressed_x_l1, mean_l1, sigma_l1, prob_l1
            ) + feature_probs_based_Gaussian_from_mixture(
                compressed_x_l2, mean_l2, sigma_l2, prob_l2
            ) + feature_probs_based_Gaussian_from_mixture(
                compressed_x_l3, mean_l3, sigma_l3, prob_l3
            ) + feature_probs_based_Gaussian_from_mixture(
                compressed_x_l4, mean_l4, sigma_l4, prob_l4
            ) + feature_probs_based_Gaussian_from_mixture(
                compressed_x_l5, mean_l5, sigma_l5, prob_l5
            ) + feature_probs_based_Gaussian_from_mixture(
                compressed_x_l6, mean_l6, sigma_l6, prob_l6
            ) + feature_probs_based_Gaussian_from_mixture(
                compressed_x_l7, mean_l7, sigma_l7, prob_l7
            ) + feature_probs_based_Gaussian_from_mixture(
                compressed_x_l8, mean_l8, sigma_l8, prob_l8
            )

            total_bits_h, _ = feature_probs_based_Gaussian_from_mixture(
                compressed_x_h, mean_h, sigma_h, prob_h
            )
            
        else:
            total_bits_l =  feature_probs_based_GMM(compressed_x_l1, mean_l1, sigma_l1, prob_l1)[0] + \
                            feature_probs_based_GMM(compressed_x_l2, mean_l2, sigma_l2, prob_l2)[0] + \
                            feature_probs_based_GMM(compressed_x_l3, mean_l3, sigma_l3, prob_l3)[0] + \
                            feature_probs_based_GMM(compressed_x_l4, mean_l4, sigma_l4, prob_l4)[0] + \
                            feature_probs_based_GMM(compressed_x_l5, mean_l5, sigma_l5, prob_l5)[0] + \
                            feature_probs_based_GMM(compressed_x_l6, mean_l6, sigma_l6, prob_l6)[0] + \
                            feature_probs_based_GMM(compressed_x_l7, mean_l7, sigma_l7, prob_l7)[0] + \
                            feature_probs_based_GMM(compressed_x_l8, mean_l8, sigma_l8, prob_l8)[0] 
            
            total_bits_h = feature_probs_based_GMM(compressed_x_h, mean_h, sigma_h, prob_h)[0]
 
        total_bits_feature = iclr18_estimate_bits_z(compressed_z_l1)[0] + iclr18_estimate_bits_h(compressed_z_h)[0] + \
                            iclr18_estimate_bits_z(compressed_z_l2)[0]  + \
                            iclr18_estimate_bits_z(compressed_z_l3)[0]  + \
                            iclr18_estimate_bits_z(compressed_z_l4)[0]  + \
                            iclr18_estimate_bits_z(compressed_z_l5)[0]  + \
                            iclr18_estimate_bits_z(compressed_z_l6)[0]  + \
                            iclr18_estimate_bits_z(compressed_z_l7)[0]  + \
                            iclr18_estimate_bits_z(compressed_z_l8)[0]   
    
        bpp_feature_l = (total_bits_l) / (batch_size * im_shape[3] * im_shape[4] * 8)
        bpp_feature_h = (total_bits_h) / (batch_size * im_shape[3] * im_shape[4] * 8)
        bpp_z = total_bits_feature / (batch_size * im_shape[3] * im_shape[4] * 8)

        bpp = bpp_feature_l + bpp_feature_h + bpp_z
        
        bpp_loss = bpp 

        return clipped_recon_image, mse_loss, bpp_loss, torch.tensor([0]), bpp_z, bpp, bpp_feature_l, bpp_feature_h


    @torch.no_grad()
    def encode_hl(self, x):
        B, T, C, H, W = x.shape
        input_folded = x.reshape(B * T, C, H, W)

        mid_feature = self.pre_encoder(input_folded)
        
        # 1. Encoder 切块 (验证时也生效)
        x_l_folded, x_h_folded = self._chunked_forward(self.Encoder, mid_feature, chunks=4)

        x_l_all = x_l_folded.view(B, T, -1, x_l_folded.size(2), x_l_folded.size(3))
        x_h_all = x_h_folded.view(B, T, -1, x_h_folded.size(2), x_h_folded.size(3))
        
        x_l_for_spim = x_l_all.permute(1, 0, 2, 3, 4).contiguous()  # [T, P, C, h, w]
        x_l_folded_for_spim = x_l_for_spim.view(T * B, -1, x_l_all.size(3), x_l_all.size(4))  # [(T*P), C, h, w]

        x_l_folded_spim = self._spatial_merge_interaction(x_l_folded_for_spim, self.spim_layer_l, chunks=16)

        x_l_folded_fused = self._chunked_forward(
            self.spim_fusion_l,
            x_l_folded_for_spim,
            x_l_folded_spim,
            chunks=16
        )

        x_l_all_spim = x_l_folded_fused.view(T, B, -1, x_l_folded_fused.size(2), x_l_folded_fused.size(3)) \
                                    .permute(1, 0, 2, 3, 4).contiguous()

        (x_l1, x_l2, x_l3, x_l4, x_l5, x_l6, x_l7, x_l8) = torch.unbind(x_l_all_spim, dim=1)
        (x_h1, x_h2, x_h3, x_h4, x_h5, x_h6, x_h7, x_h8) = torch.unbind(x_h_all, dim=1)

        x_h = self.fuse_features_xh(torch.cat([x_h1, x_h2, x_h3, x_h4, x_h5, x_h6, x_h7, x_h8], dim=1))

        compressed_x_l1 = torch.round(x_l1)
        compressed_x_l2 = torch.round(x_l2)
        compressed_x_l3 = torch.round(x_l3)
        compressed_x_l4 = torch.round(x_l4)
        compressed_x_l5 = torch.round(x_l5)
        compressed_x_l6 = torch.round(x_l6)
        compressed_x_l7 = torch.round(x_l7)
        compressed_x_l8 = torch.round(x_l8)

        compressed_x_h = torch.round(x_h)

        comp_x_l_all = torch.stack([
            compressed_x_l1, compressed_x_l2, compressed_x_l3, compressed_x_l4,
            compressed_x_l5, compressed_x_l6, compressed_x_l7, compressed_x_l8
        ], dim=1)
        
        comp_x_h_all = compressed_x_h.unsqueeze(1).expand(-1, 8, -1, -1, -1)
        
        comp_x_l_folded = comp_x_l_all.reshape(B * T, -1, x_l1.size(2), x_l1.size(3))
        comp_x_h_folded = comp_x_h_all.reshape(B * T, -1, x_h.size(2), x_h.size(3))

        sate_com_l_folded, sate_com_h_folded = self._chunked_forward(
            self.comp_Decoder, comp_x_l_folded, comp_x_h_folded, chunks=16
        )

        mid_hl_out = self._chunked_forward(self.Decoder, sate_com_l_folded, sate_com_h_folded, chunks=16)
        
        # mid_hl_out = mid_hl_out.view(B*T, -1, mid_hl_out.shape[-2], mid_hl_out.shape[-1])
        return mid_hl_out # [B, C, H, W]

    @torch.no_grad()
    def encode_z(self, x):
        B, T, C, H, W = x.shape
        input_folded = x.reshape(B * T, C, H, W)

        latent_folded = self._chunked_forward(self._forward_comp_z_block, input_folded, chunks=16, use_checkpoint=False)
        return latent_folded
    
    @torch.no_grad()
    def encode(self, x):
        B, T, C, H, W = x.shape
        input_folded = x.reshape(B * T, C, H, W)

        latent_folded = self._chunked_forward(self._forward_comp_z_block, input_folded, chunks=16, use_checkpoint=False)

        mid_feature = self.pre_encoder(input_folded)

        x_l_folded, x_h_folded = self._chunked_forward(self.Encoder, mid_feature, chunks=4)

        x_l_all = x_l_folded.view(B, T, -1, x_l_folded.size(2), x_l_folded.size(3))
        x_h_all = x_h_folded.view(B, T, -1, x_h_folded.size(2), x_h_folded.size(3))
        
        x_l_for_spim = x_l_all.permute(1, 0, 2, 3, 4).contiguous()  # [T, P, C, h, w]
        x_l_folded_for_spim = x_l_for_spim.view(T * B, -1, x_l_all.size(3), x_l_all.size(4))  # [(T*P), C, h, w]

        x_l_folded_spim = self._spatial_merge_interaction(x_l_folded_for_spim, self.spim_layer_l, chunks=16)

        x_l_folded_fused = self._chunked_forward(
            self.spim_fusion_l,
            x_l_folded_for_spim,
            x_l_folded_spim,
            chunks=16
        )

        x_l_all_spim = x_l_folded_fused.view(T, B, -1, x_l_folded_fused.size(2), x_l_folded_fused.size(3)) \
                                    .permute(1, 0, 2, 3, 4).contiguous()

        (x_l1, x_l2, x_l3, x_l4, x_l5, x_l6, x_l7, x_l8) = torch.unbind(x_l_all_spim, dim=1)
        (x_h1, x_h2, x_h3, x_h4, x_h5, x_h6, x_h7, x_h8) = torch.unbind(x_h_all, dim=1)

        x_h = self.fuse_features_xh(torch.cat([x_h1, x_h2, x_h3, x_h4, x_h5, x_h6, x_h7, x_h8], dim=1))

        compressed_x_l1 = torch.round(x_l1)
        compressed_x_l2 = torch.round(x_l2)
        compressed_x_l3 = torch.round(x_l3)
        compressed_x_l4 = torch.round(x_l4)
        compressed_x_l5 = torch.round(x_l5)
        compressed_x_l6 = torch.round(x_l6)
        compressed_x_l7 = torch.round(x_l7)
        compressed_x_l8 = torch.round(x_l8)

        compressed_x_h = torch.round(x_h)

        comp_x_l_all = torch.stack([
            compressed_x_l1, compressed_x_l2, compressed_x_l3, compressed_x_l4,
            compressed_x_l5, compressed_x_l6, compressed_x_l7, compressed_x_l8
        ], dim=1)
        
        comp_x_h_all = x_h.unsqueeze(1).expand(-1, 8, -1, -1, -1)
        
        comp_x_l_folded = comp_x_l_all.reshape(B * T, -1, x_l1.size(2), x_l1.size(3))
        comp_x_h_folded = comp_x_h_all.reshape(B * T, -1, x_h.size(2), x_h.size(3))

        sate_com_l_folded, sate_com_h_folded = self._chunked_forward(
            self.comp_Decoder, comp_x_l_folded, comp_x_h_folded, chunks=16
        )

        mid_hl_out = self._chunked_forward(self.Decoder, sate_com_l_folded, sate_com_h_folded, chunks=16)

        return mid_hl_out, latent_folded # Shape: [B * T, c, h, w]

    @torch.no_grad()
    def decode(self, z, hint):
        mid_feature = torch.cat([hint, z], dim=1)
        return self.post_decoder(mid_feature)

class CompNet_TimeBatch_SPIM_wo(nn.Module):
    def __init__(self, out_channel_N=128, out_channel_M=192, lamb=2048, band=12, use_gaussian_bpp: bool = False, grid_dim=4, p_eq_total: float = 0.6, eq_angle_pool=(0,0,0,1,2,3)):       
        super(CompNet_TimeBatch_SPIM_wo, self).__init__()
        self.p_eq_total = float(p_eq_total)
        self.eq_angle_pool = tuple(eq_angle_pool)

        self.pre_encoder = DownEncoder(in_c=band, out_c=16)
        self.post_decoder = UpDecoder(in_c=32, out_c=band)

        self.Encoder = new_Analysis_net_final(out_channel_N = out_channel_N, out_channel_M = out_channel_M, inpband = 16)

        self.comp_Decoder = new_Compress_Synthesis_net_final(out_channel_N = out_channel_N, out_channel_M = out_channel_M, outband = out_channel_N)
        
        self.comp_Encoder = EQVAE_Encoder(
            ch=out_channel_N,
            out_ch=band,
            ch_mult=(1, 2, 4, 4),
            num_res_blocks=2,
            attn_resolutions=[],
            dropout=0.0,
            resamp_with_conv=True,
            in_channels=12,
            resolution=512,
            z_channels=16,
            double_z=True,
        )
        
        self.Decoder = new_Compress_Decoder_final(out_channel_N = out_channel_N, out_channel_M = out_channel_M, outband = 16)
        self.fuse_features_xh = nn.Conv2d(8 * out_channel_M, out_channel_M, kernel_size=1)
        self.fuse_features_zh = nn.Conv2d(8 * out_channel_N, out_channel_N, kernel_size=1)
        self.fuse_mean = nn.Conv2d(8 * out_channel_M, out_channel_M, kernel_size=1)
        self.fuse_sigma = nn.Conv2d(8 * out_channel_M, out_channel_M, kernel_size=1)
        self.fuse_prob = nn.Conv2d(8 * out_channel_M, out_channel_M, kernel_size=1)
        self.grid_dim = grid_dim

        self.spim_layer_l = spim(
            embed_dims=out_channel_M, 
            num_heads=4,
            feedforward_channels=4 * out_channel_M,
            drop_path_rate=0.1,
            norm_cfg=dict(type='LN'),
            batch_first=False
        )
        
        self.spim_fusion_l = GlobalLocalFusion(out_channel_M)

        self.priorEncoder = Analysis_prior_net(out_channel_N = out_channel_N, out_channel_M = out_channel_M)
        self.priorDecoder = Synthesis_prior_net(out_channel_N = out_channel_N, out_channel_M = out_channel_M)        
        
        self.bitEstimator_z = BitEstimator(out_channel_N) 
        self.bitEstimator_h = BitEstimator(out_channel_N) 
        
        self.entropy = DualGMMEntropy(out_channel_M)
        self.out_channel_N = out_channel_N
        self.out_channel_M = out_channel_M
        # bpp 计算模式：False 使用原始 GMM（Laplace mixture），True 使用类似 GaussianConditional 的高斯近似
        self.use_gaussian_bpp = use_gaussian_bpp
        
        self.lamb = lamb
        self.iwt = IWT()
        self.dwt = DWT()
        self.quant_conv_l = torch.nn.Conv2d(2*16, 2*16, 1)
        self.quant_conv_h = torch.nn.Conv2d(2*8, 2*8, 1)
        self.post_quant_conv_l = torch.nn.Conv2d(16, 16, 1)
        self.post_quant_conv_h = torch.nn.Conv2d(8, 8, 1)


        self.mse = nn.MSELoss(reduction='mean')

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight.data, mode='fan_out')   
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight.data, mode='fan_out')   

    def _chunked_forward(self, module, *inputs, chunks=2, use_checkpoint=None): 
        if use_checkpoint is None:
            use_checkpoint = self.training
        chunked_inputs = [torch.chunk(inp, chunks, dim=0) for inp in inputs]
        outputs = []
        
        for i in range(len(chunked_inputs[0])):
            chunk_args = [c[i] for c in chunked_inputs]
            
            if use_checkpoint:
                # 训练模式：节省显存的核心
                out = checkpoint(module, *chunk_args, use_reentrant=False)
            else:
                # 验证模式：不计算梯度，但通过切块降低峰值显存
                with torch.no_grad():
                    out = module(*chunk_args)
            outputs.append(out)
            
        # 拼接结果
        if isinstance(outputs[0], tuple):
            cat_outs = []
            for j in range(len(outputs[0])):
                cat_outs.append(torch.cat([out[j] for out in outputs], dim=0))
            return tuple(cat_outs)
        else:
            return torch.cat(outputs, dim=0)

    def _spatial_merge_interaction(self, y, spim_module, chunks=8):
        """[SPIM 通用交互函数：强制切块执行]"""
        y_local_big = rearrange(y, '(b gh gw) c h w -> b c (gh h) (gw w)', 
                                gh=self.grid_dim, gw=self.grid_dim)
        b_real, c, h_big, w_big = y_local_big.shape
        y_flat_local = rearrange(y_local_big, 'b c h w -> (h w) b c').contiguous()

        chunked_y = torch.chunk(y_flat_local, chunks, dim=1)
        outputs = []
        for y_chunk in chunked_y:
            if self.training:
                out_chunk = checkpoint(spim_module, y_chunk, use_reentrant=False)
            else:
                with torch.no_grad():
                    out_chunk = spim_module(y_chunk)
            outputs.append(out_chunk)
        y_flat_local_out = torch.cat(outputs, dim=1)

        y_local_big_out = rearrange(y_flat_local_out, '(h w) b c -> b c h w', h=h_big, w=w_big)
        y_small = rearrange(y_local_big_out, 'b c (gh h) (gw w) -> (b gh gw) c h w', 
                            gh=self.grid_dim, gw=self.grid_dim)
        return y_small

    def forward(self, input_image):
        batch_size, time_num, _, _, _ = input_image.size()
        # print("input_image.shape", input_image.shape) 
        device = torch.device("cuda" if input_image.is_cuda else "cpu")

        quant_noise_z = torch.zeros(input_image.size(0), self.out_channel_N, 
                                    input_image.size(4) // 64 // 4, 
                                    input_image.size(4) // 64 // 4).to(device)
        
        quant_noise_z1 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z2 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z3 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z4 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z5 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z6 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z7 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z8 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_x = torch.zeros(input_image.size(0), self.out_channel_M, input_image.size(4) // 16 // 4,
                                    input_image.size(4) // 16 // 4).to(device)
        quant_noise_x1 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x), -0.5, 0.5)
        quant_noise_x2 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x), -0.5, 0.5)
        quant_noise_x3 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x), -0.5, 0.5)
        quant_noise_x4 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x), -0.5, 0.5)
        quant_noise_x5 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x), -0.5, 0.5)
        quant_noise_x6 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x), -0.5, 0.5)
        quant_noise_x7 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x), -0.5, 0.5)
        quant_noise_x8 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x), -0.5, 0.5)
        quant_noise_z_h = torch.zeros(input_image.size(0), self.out_channel_N, 
                                    input_image.size(4) // 64 // 4, 
                                    input_image.size(4) // 64 // 4).to(device)
        
        quant_noise_z_h = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z_h), -0.5, 0.5)
        
        quant_noise_x_h = torch.zeros(input_image.size(0), self.out_channel_M, input_image.size(4) // 16 // 4,
                                    input_image.size(4) // 16 // 4).to(device)
        quant_noise_x_h1 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x_h), -0.5, 0.5)
        quant_noise_x_h2 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x_h), -0.5, 0.5)
        quant_noise_x_h3 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x_h), -0.5, 0.5)
        quant_noise_x_h4 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x_h), -0.5, 0.5)
        quant_noise_x_h5 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x_h), -0.5, 0.5)
        quant_noise_x_h6 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x_h), -0.5, 0.5)
        quant_noise_x_h7 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x_h), -0.5, 0.5)
        quant_noise_x_h8 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_x_h), -0.5, 0.5)
        quant_noise_z_h1 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z_h2 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z_h3 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z_h4 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z_h5 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z_h6 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z_h7 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)
        quant_noise_z_h8 = torch.nn.init.uniform_(torch.zeros_like(quant_noise_z), -0.5, 0.5)


        B, T, C, H, W = input_image.shape
        input_folded = input_image.reshape(B * T, C, H, W)

        mid_feature = self.pre_encoder(input_folded)
        
        # 1. Encoder 切块 (验证时也生效)
        x_l_folded, x_h_folded = self._chunked_forward(self.Encoder, mid_feature, chunks=4)
        
        x_l_all = x_l_folded.view(B, T, -1, x_l_folded.size(2), x_l_folded.size(3))
        x_h_all = x_h_folded.view(B, T, -1, x_h_folded.size(2), x_h_folded.size(3))
        
        x_l_for_spim = x_l_all.permute(1, 0, 2, 3, 4).contiguous()  # [T, P, C, h, w]
        x_l_folded_for_spim = x_l_for_spim.view(T * B, -1, x_l_all.size(3), x_l_all.size(4))  # [(T*P), C, h, w]

        x_l_folded_spim = self._spatial_merge_interaction(x_l_folded_for_spim, self.spim_layer_l, chunks=16)

        # gated fusion 必须用同样的顺序（否则又错配）
        x_l_folded_fused = self._chunked_forward(
            self.spim_fusion_l,
            x_l_folded_for_spim,
            x_l_folded_spim,
            chunks=16
        )

        x_l_all_spim = x_l_folded_fused.view(T, B, -1, x_l_folded_fused.size(2), x_l_folded_fused.size(3)) \
                                    .permute(1, 0, 2, 3, 4).contiguous()
        

        (x_l1, x_l2, x_l3, x_l4, x_l5, x_l6, x_l7, x_l8) = torch.unbind(x_l_all_spim, dim=1)
        (x_h1, x_h2, x_h3, x_h4, x_h5, x_h6, x_h7, x_h8) = torch.unbind(x_h_all, dim=1)

        z_l1, z_h1 = self.priorEncoder(x_l1, x_h1)
        z_l2, z_h2 = self.priorEncoder(x_l2, x_h2)
        z_l3, z_h3 = self.priorEncoder(x_l3, x_h3)
        z_l4, z_h4 = self.priorEncoder(x_l4, x_h4)
        z_l5, z_h5 = self.priorEncoder(x_l5, x_h5)
        z_l6, z_h6 = self.priorEncoder(x_l6, x_h6)
        z_l7, z_h7 = self.priorEncoder(x_l7, x_h7)
        z_l8, z_h8 = self.priorEncoder(x_l8, x_h8)
        
        if self.training:

            compressed_x_l1 = x_l1 + quant_noise_x1
            compressed_x_l2 = x_l2 + quant_noise_x2
            compressed_x_l3 = x_l3 + quant_noise_x3
            compressed_x_l4 = x_l4 + quant_noise_x4
            compressed_x_l5 = x_l5 + quant_noise_x5
            compressed_x_l6 = x_l6 + quant_noise_x6
            compressed_x_l7 = x_l7 + quant_noise_x7
            compressed_x_l8 = x_l8 + quant_noise_x8
            
            compressed_z_l1 = z_l1 + quant_noise_z1
            compressed_z_l2 = z_l2 + quant_noise_z2
            compressed_z_l3 = z_l3 + quant_noise_z3
            compressed_z_l4 = z_l4 + quant_noise_z4
            compressed_z_l5 = z_l5 + quant_noise_z5
            compressed_z_l6 = z_l6 + quant_noise_z6
            compressed_z_l7 = z_l7 + quant_noise_z7
            compressed_z_l8 = z_l8 + quant_noise_z8
            compressed_z_h1 = z_h1 + quant_noise_z_h1
            compressed_z_h2 = z_h2 + quant_noise_z_h2
            compressed_z_h3 = z_h3 + quant_noise_z_h3
            compressed_z_h4 = z_h4 + quant_noise_z_h4
            compressed_z_h5 = z_h5 + quant_noise_z_h5
            compressed_z_h6 = z_h6 + quant_noise_z_h6
            compressed_z_h7 = z_h7 + quant_noise_z_h7
            compressed_z_h8 = z_h8 + quant_noise_z_h8
            
            compressed_x_h1 = x_h1 + quant_noise_x_h1
            compressed_x_h2 = x_h2 + quant_noise_x_h2
            compressed_x_h3 = x_h3 + quant_noise_x_h3
            compressed_x_h4 = x_h4 + quant_noise_x_h4
            compressed_x_h5 = x_h5 + quant_noise_x_h5
            compressed_x_h6 = x_h6 + quant_noise_x_h6
            compressed_x_h7 = x_h7 + quant_noise_x_h7
            compressed_x_h8 = x_h8 + quant_noise_x_h8
            
        else:
            compressed_x_l1 = torch.round(x_l1)
            compressed_x_l2 = torch.round(x_l2)
            compressed_x_l3 = torch.round(x_l3)
            compressed_x_l4 = torch.round(x_l4)
            compressed_x_l5 = torch.round(x_l5)
            compressed_x_l6 = torch.round(x_l6)
            compressed_x_l7 = torch.round(x_l7)
            compressed_x_l8 = torch.round(x_l8)
            compressed_z_l1 = torch.round(z_l1)
            compressed_z_l2 = torch.round(z_l2)
            compressed_z_l3 = torch.round(z_l3)
            compressed_z_l4 = torch.round(z_l4)
            compressed_z_l5 = torch.round(z_l5)
            compressed_z_l6 = torch.round(z_l6)
            compressed_z_l7 = torch.round(z_l7)
            compressed_z_l8 = torch.round(z_l8)
            compressed_z_h1 = torch.round(z_h1)
            compressed_z_h2 = torch.round(z_h2)
            compressed_z_h3 = torch.round(z_h3)
            compressed_z_h4 = torch.round(z_h4)
            compressed_z_h5 = torch.round(z_h5)
            compressed_z_h6 = torch.round(z_h6)
            compressed_z_h7 = torch.round(z_h7)
            compressed_z_h8 = torch.round(z_h8)
            compressed_x_h1 = torch.round(x_h1)
            compressed_x_h2 = torch.round(x_h2)
            compressed_x_h3 = torch.round(x_h3)
            compressed_x_h4 = torch.round(x_h4)
            compressed_x_h5 = torch.round(x_h5)
            compressed_x_h6 = torch.round(x_h6)
            compressed_x_h7 = torch.round(x_h7)
            compressed_x_h8 = torch.round(x_h8)

        z_hat_l1, z_hat_h1 = self.priorDecoder(z_l1, z_h1)
        z_hat_l2, z_hat_h2 = self.priorDecoder(z_l2, z_h2)
        z_hat_l3, z_hat_h3 = self.priorDecoder(z_l3, z_h3)
        z_hat_l4, z_hat_h4 = self.priorDecoder(z_l4, z_h4)
        z_hat_l5, z_hat_h5 = self.priorDecoder(z_l5, z_h5)
        z_hat_l6, z_hat_h6 = self.priorDecoder(z_l6, z_h6)
        z_hat_l7, z_hat_h7 = self.priorDecoder(z_l7, z_h7)
        z_hat_l8, z_hat_h8 = self.priorDecoder(z_l8, z_h8)

      
        [mean_l1, sigma_l1, prob_l1], [mean_h1, sigma_h1, prob_h1] = self.entropy(
            z_hat_l1, z_hat_h1, compressed_x_l1, compressed_x_h1
        )
        [mean_l2, sigma_l2, prob_l2], [mean_h2, sigma_h2, prob_h2] = self.entropy(
            z_hat_l2, z_hat_h2, compressed_x_l2, compressed_x_h2
        )
        [mean_l3, sigma_l3, prob_l3], [mean_h3, sigma_h3, prob_h3] = self.entropy(
            z_hat_l3, z_hat_h3, compressed_x_l3, compressed_x_h3
        )
        [mean_l4, sigma_l4, prob_l4], [mean_h4, sigma_h4, prob_h4] = self.entropy(
            z_hat_l4, z_hat_h4, compressed_x_l4, compressed_x_h4
        )
        [mean_l5, sigma_l5, prob_l5], [mean_h5, sigma_h5, prob_h5] = self.entropy(
            z_hat_l5, z_hat_h5, compressed_x_l5, compressed_x_h5
        )
        [mean_l6, sigma_l6, prob_l6], [mean_h6, sigma_h6, prob_h6] = self.entropy(
            z_hat_l6, z_hat_h6, compressed_x_l6, compressed_x_h6
        )
        [mean_l7, sigma_l7, prob_l7], [mean_h7, sigma_h7, prob_h7] = self.entropy(
            z_hat_l7, z_hat_h7, compressed_x_l7, compressed_x_h7 
        )
        [mean_l8, sigma_l8, prob_l8], [mean_h8, sigma_h8, prob_h8] = self.entropy(
            z_hat_l8, z_hat_h8, compressed_x_l8, compressed_x_h8
        )
        
        mean_h = (mean_h1 + mean_h2 + mean_h3 + mean_h4 + mean_h5 + mean_h6 + mean_h7 + mean_h8) / 8
        sigma_h = (sigma_h1 + sigma_h2 + sigma_h3 + sigma_h4 + sigma_h5 + sigma_h6 + sigma_h7 + sigma_h8) / 8
        prob_h = (prob_h1 + prob_h2 + prob_h3 + prob_h4 + prob_h5 + prob_h6 + prob_h7 + prob_h8) / 8
       
        comp_x_l_all = torch.stack([
            compressed_x_l1, compressed_x_l2, compressed_x_l3, compressed_x_l4,
            compressed_x_l5, compressed_x_l6, compressed_x_l7, compressed_x_l8
        ], dim=1)
        
        comp_x_h_all = torch.stack([
            compressed_x_h1, compressed_x_h2, compressed_x_h3, compressed_x_h4,
            compressed_x_h5, compressed_x_h6, compressed_x_h7, compressed_x_h8
        ], dim=1)
        
        comp_x_l_folded = comp_x_l_all.reshape(B * T, -1, x_l1.size(2), x_l1.size(3))
        comp_x_h_folded = comp_x_h_all.reshape(B * T, -1, x_h1.size(2), x_h1.size(3))

        sate_com_l_folded, sate_com_h_folded = self._chunked_forward(
            self.comp_Decoder, comp_x_l_folded, comp_x_h_folded, chunks=16)

        # 5. 完美展开回原维度 -> [B, 8, C, H, W]
        sate_com_l_all = sate_com_l_folded.view(B, T, -1, sate_com_l_folded.size(2), sate_com_l_folded.size(3))
        sate_com_h_all = sate_com_h_folded.view(B, T, -1, sate_com_h_folded.size(2), sate_com_h_folded.size(3))

        # 6. 解包回原来的独立变量 (为了无缝兼容你下游现有的代码)
        (sate_com_l1, sate_com_l2, sate_com_l3, sate_com_l4, 
         sate_com_l5, sate_com_l6, sate_com_l7, sate_com_l8) = torch.unbind(sate_com_l_all, dim=1)
        
        (sate_com_h1, sate_com_h2, sate_com_h3, sate_com_h4, 
         sate_com_h5, sate_com_h6, sate_com_h7, sate_com_h8) = torch.unbind(sate_com_h_all, dim=1)

        def _forward_comp_z_block(x):
            with torch.no_grad():
                comp_z_raw = self.comp_Encoder(x)              # [B,32,Hc,Wc]
                comp_z_raw = self.quant_conv_l(comp_z_raw)
                pre_posterior = DiagonalGaussianDistribution(comp_z_raw)
                z_pre = pre_posterior.sample()                 # [B,16,Hc,Wc]
                # dec_z = self.post_quant_conv_l(z_pre)          # [B, 16, Hc, Wc]
                return z_pre

        dec_z_folded = self._chunked_forward(_forward_comp_z_block, input_folded, chunks=16, use_checkpoint=False)
        
        # kl_pre = kl_folded.mean()

        dec_z_all = dec_z_folded.view(B, T, -1, dec_z_folded.size(2), dec_z_folded.size(3))
        z_list = torch.unbind(dec_z_all, dim=1)

        dec_z_h1 = sate_com_h1 
        dec_z_h2 = sate_com_h2
        dec_z_h3 = sate_com_h3
        dec_z_h4 = sate_com_h4
        dec_z_h5 = sate_com_h5
        dec_z_h6 = sate_com_h6
        dec_z_h7 = sate_com_h7
        dec_z_h8 = sate_com_h8        
    
        sate_com_l_all = torch.stack([sate_com_l1, sate_com_l2, sate_com_l3, sate_com_l4, 
                                      sate_com_l5, sate_com_l6, sate_com_l7, sate_com_l8], dim=1)
        dec_z_h_all = torch.stack([dec_z_h1, dec_z_h2, dec_z_h3, dec_z_h4, 
                                   dec_z_h5, dec_z_h6, dec_z_h7, dec_z_h8], dim=1)

        B, T, C_l, H_l, W_l = sate_com_l_all.shape
        _, _, C_h, H_h, W_h = dec_z_h_all.shape

        
        sate_com_l_folded = sate_com_l_all.view(B * T, C_l, H_l, W_l)
        dec_z_h_folded = dec_z_h_all.view(B * T, C_h, H_h, W_h)

        mid_hl_out = self._chunked_forward(self.Decoder, sate_com_l_folded, dec_z_h_folded, chunks=16)
        
        mid_hl_out_list = mid_hl_out.view(B, T, -1, mid_hl_out.shape[-2], mid_hl_out.shape[-1]).unbind(dim=1)
        
        recon_image = []
        for mid_hl, latent in zip(mid_hl_out_list, z_list):
            recon_image.append(self.post_decoder(torch.cat([mid_hl, latent], dim=1)))
        
        recon_image = torch.stack(recon_image, dim=1)

        mse_loss = (self.lamb * 2 * torch.mean((recon_image - input_image).pow(2))) / (8)
        
        clipped_recon_image = recon_image 
        im_shape = input_image.size()


        # 原始 GMM（Laplace mixture）bpp 估计
        def feature_probs_based_GMM(feature, means, sigmas, weights):
            mean1 = torch.squeeze(means[:, :, :, :, 0])
            mean2 = torch.squeeze(means[:, :, :, :, 1])
            mean3 = torch.squeeze(means[:, :, :, :, 2])
            sigma1 = torch.squeeze(sigmas[:, :, :, :, 0])
            sigma2 = torch.squeeze(sigmas[:, :, :, :, 1])
            sigma3 = torch.squeeze(sigmas[:, :, :, :, 2])

            weight1, weight2, weight3 = torch.squeeze(weights[:, :, :, :, 0]), torch.squeeze(weights[:, :, :, :, 1]), torch.squeeze(weights[:, :, :, :, 2])
            sigma1, sigma2, sigma3 = sigma1.clamp(1e-10, 1e10), sigma2.clamp(1e-10, 1e10), sigma3.clamp(1e-10, 1e10)
            gaussian1 = torch.distributions.laplace.Laplace(mean1, sigma1)
            gaussian2 = torch.distributions.laplace.Laplace(mean2, sigma2)
            gaussian3 = torch.distributions.laplace.Laplace(mean3, sigma3)
            prob1 = gaussian1.cdf(feature + 0.5) - gaussian1.cdf(feature - 0.5)
            prob2 = gaussian2.cdf(feature + 0.5) - gaussian2.cdf(feature - 0.5)
            prob3 = gaussian3.cdf(feature + 0.5) - gaussian3.cdf(feature - 0.5)

            probs = weight1 * prob1 + weight2 * prob2 + weight3 * prob3
            total_bits = torch.sum(torch.clamp(-1.0 * torch.log(probs + 1e-10) / math.log(2.0), 0, 50))
            return total_bits, probs

        # 高斯近似分支：将 GMM 参数折合为单高斯（类似 GaussianConditional 的 mean/scale）
        def feature_probs_based_Gaussian_from_mixture(feature, means, sigmas, weights):
            """
            feature: [N, C, H, W]
            means/sigmas/weights: [N, C, H, W, K]
            先按混合权重求等效均值和方差，再视为单高斯做量化概率估计。
            """
            # 有效均值 mu_eff = sum_k w_k * mu_k
            mu_eff = torch.sum(weights * means, dim=-1)
            # 二阶矩 E[x^2] ≈ sum_k w_k * (sigma_k^2 + mu_k^2)
            second_moment = torch.sum(weights * (sigmas ** 2 + means ** 2), dim=-1)
            var_eff = (second_moment - mu_eff ** 2).clamp(1e-10, 1e10)
            sigma_eff = torch.sqrt(var_eff)

            gaussian = torch.distributions.normal.Normal(mu_eff, sigma_eff)
            prob = gaussian.cdf(feature + 0.5) - gaussian.cdf(feature - 0.5)
            total_bits = torch.sum(
                torch.clamp(-1.0 * torch.log(prob + 1e-10) / math.log(2.0), 0, 50)
            )
            return total_bits, prob
        
        def iclr18_estimate_bits_z(z):
            prob = self.bitEstimator_z(z + 0.5) - self.bitEstimator_z(z - 0.5)
            total_bits = torch.sum(torch.clamp(-1.0 * torch.log(prob + 1e-10) / math.log(2.0), 0, 50))
            return total_bits, prob
        def iclr18_estimate_bits_h(z):
            prob = self.bitEstimator_h(z + 0.5) - self.bitEstimator_h(z - 0.5)
            total_bits = torch.sum(torch.clamp(-1.0 * torch.log(prob + 1e-10) / math.log(2.0), 0, 50))
            return total_bits, prob
        
        # 根据标志选择 GMM（Laplace 混合）或高斯近似分支
        if self.use_gaussian_bpp:
            total_bits_l, _ = feature_probs_based_Gaussian_from_mixture(
                compressed_x_l1, mean_l1, sigma_l1, prob_l1
            ) + feature_probs_based_Gaussian_from_mixture(
                compressed_x_l2, mean_l2, sigma_l2, prob_l2
            ) + feature_probs_based_Gaussian_from_mixture(
                compressed_x_l3, mean_l3, sigma_l3, prob_l3
            ) + feature_probs_based_Gaussian_from_mixture(
                compressed_x_l4, mean_l4, sigma_l4, prob_l4
            ) + feature_probs_based_Gaussian_from_mixture(
                compressed_x_l5, mean_l5, sigma_l5, prob_l5
            ) + feature_probs_based_Gaussian_from_mixture(
                compressed_x_l6, mean_l6, sigma_l6, prob_l6
            ) + feature_probs_based_Gaussian_from_mixture(
                compressed_x_l7, mean_l7, sigma_l7, prob_l7
            ) + feature_probs_based_Gaussian_from_mixture(
                compressed_x_l8, mean_l8, sigma_l8, prob_l8
            )

            total_bits_h = feature_probs_based_Gaussian_from_mixture(
                compressed_x_h1, mean_h1, sigma_h1, prob_h1
            )[0] + feature_probs_based_Gaussian_from_mixture(
                compressed_x_h2, mean_h2, sigma_h2, prob_h2
            )[0] + feature_probs_based_Gaussian_from_mixture(
                compressed_x_h3, mean_h3, sigma_h3, prob_h3
            )[0] + feature_probs_based_Gaussian_from_mixture(
                compressed_x_h4, mean_h4, sigma_h4, prob_h4
            )[0] + feature_probs_based_Gaussian_from_mixture(
                compressed_x_h5, mean_h5, sigma_h5, prob_h5
            )[0] + feature_probs_based_Gaussian_from_mixture(
                compressed_x_h6, mean_h6, sigma_h6, prob_h6
            )[0] + feature_probs_based_Gaussian_from_mixture(
                compressed_x_h7, mean_h7, sigma_h7, prob_h7
            )[0] + feature_probs_based_Gaussian_from_mixture(
                compressed_x_h8, mean_h8, sigma_h8, prob_h8
            )[0]
            
        else:
            total_bits_l =  feature_probs_based_GMM(compressed_x_l1, mean_l1, sigma_l1, prob_l1)[0] + \
                            feature_probs_based_GMM(compressed_x_l2, mean_l2, sigma_l2, prob_l2)[0] + \
                            feature_probs_based_GMM(compressed_x_l3, mean_l3, sigma_l3, prob_l3)[0] + \
                            feature_probs_based_GMM(compressed_x_l4, mean_l4, sigma_l4, prob_l4)[0] + \
                            feature_probs_based_GMM(compressed_x_l5, mean_l5, sigma_l5, prob_l5)[0] + \
                            feature_probs_based_GMM(compressed_x_l6, mean_l6, sigma_l6, prob_l6)[0] + \
                            feature_probs_based_GMM(compressed_x_l7, mean_l7, sigma_l7, prob_l7)[0] + \
                            feature_probs_based_GMM(compressed_x_l8, mean_l8, sigma_l8, prob_l8)[0] 
            
            total_bits_h = feature_probs_based_GMM(compressed_x_h1, mean_h1, sigma_h1, prob_h1)[0] + \
                           feature_probs_based_GMM(compressed_x_h2, mean_h2, sigma_h2, prob_h2)[0] + \
                           feature_probs_based_GMM(compressed_x_h3, mean_h3, sigma_h3, prob_h3)[0] + \
                           feature_probs_based_GMM(compressed_x_h4, mean_h4, sigma_h4, prob_h4)[0] + \
                           feature_probs_based_GMM(compressed_x_h5, mean_h5, sigma_h5, prob_h5)[0] + \
                           feature_probs_based_GMM(compressed_x_h6, mean_h6, sigma_h6, prob_h6)[0] + \
                           feature_probs_based_GMM(compressed_x_h7, mean_h7, sigma_h7, prob_h7)[0] + \
                           feature_probs_based_GMM(compressed_x_h8, mean_h8, sigma_h8, prob_h8)[0]
 
        total_bits_feature = iclr18_estimate_bits_z(compressed_z_l1)[0] + iclr18_estimate_bits_h(compressed_z_h1)[0] + \
                            iclr18_estimate_bits_z(compressed_z_l2)[0]  + iclr18_estimate_bits_h(compressed_z_h2)[0] + \
                            iclr18_estimate_bits_z(compressed_z_l3)[0]  + iclr18_estimate_bits_h(compressed_z_h3)[0] + \
                            iclr18_estimate_bits_z(compressed_z_l4)[0]  + iclr18_estimate_bits_h(compressed_z_h4)[0] + \
                            iclr18_estimate_bits_z(compressed_z_l5)[0]  + iclr18_estimate_bits_h(compressed_z_h5)[0] + \
                            iclr18_estimate_bits_z(compressed_z_l6)[0]  + iclr18_estimate_bits_h(compressed_z_h6)[0] + \
                            iclr18_estimate_bits_z(compressed_z_l7)[0]  + iclr18_estimate_bits_h(compressed_z_h7)[0] + \
                            iclr18_estimate_bits_z(compressed_z_l8)[0]  + iclr18_estimate_bits_h(compressed_z_h8)[0]   
    
        bpp_feature_l = (total_bits_l) / (batch_size * im_shape[3] * im_shape[4] * 8)
        bpp_feature_h = (total_bits_h) / (batch_size * im_shape[3] * im_shape[4] * 8)
        bpp_z = total_bits_feature / (batch_size * im_shape[3] * im_shape[4] * 8)

        bpp = bpp_feature_l + bpp_feature_h + bpp_z
        
        bpp_loss = bpp 

        return clipped_recon_image, mse_loss, bpp_loss, torch.tensor([0]), bpp_z, bpp, bpp_feature_l, bpp_feature_h

    def encode(self, x):
        B, T, C, H, W = x.shape
        input_folded = x.reshape(B * T, C, H, W)

        mid_feature = self.pre_encoder(input_folded)
        x_l_folded, x_h_folded = self._chunked_forward(self.Encoder, mid_feature, chunks=16)
        
        x_l_all = x_l_folded.view(B, T, -1, x_l_folded.size(2), x_l_folded.size(3))
        x_h_all = x_h_folded.view(B, T, -1, x_h_folded.size(2), x_h_folded.size(3))
        
        x_l_for_spim = x_l_all.permute(1, 0, 2, 3, 4).contiguous()  # [T, P, C, h, w]
        x_l_folded_for_spim = x_l_for_spim.view(T * B, -1, x_l_all.size(3), x_l_all.size(4))  # [(T*P), C, h, w]

        x_l_folded_spim = self._spatial_merge_interaction(x_l_folded_for_spim, self.spim_layer_l, chunks=16)

        x_l_folded_fused = self._chunked_forward(
            self.spim_fusion_l,
            x_l_folded_for_spim,
            x_l_folded_spim,
            chunks=16
        )

        x_l_all_spim = x_l_folded_fused.view(T, B, -1, x_l_folded_fused.size(2), x_l_folded_fused.size(3)) \
                                    .permute(1, 0, 2, 3, 4).contiguous()
        
        (x_l1, x_l2, x_l3, x_l4, x_l5, x_l6, x_l7, x_l8) = torch.unbind(x_l_all_spim, dim=1)
        (x_h1, x_h2, x_h3, x_h4, x_h5, x_h6, x_h7, x_h8) = torch.unbind(x_h_all, dim=1)

        compressed_x_l1 = torch.round(x_l1)
        compressed_x_l2 = torch.round(x_l2)
        compressed_x_l3 = torch.round(x_l3)
        compressed_x_l4 = torch.round(x_l4)
        compressed_x_l5 = torch.round(x_l5)
        compressed_x_l6 = torch.round(x_l6)
        compressed_x_l7 = torch.round(x_l7)
        compressed_x_l8 = torch.round(x_l8)

        compressed_x_h1 = torch.round(x_h1)
        compressed_x_h2 = torch.round(x_h2)
        compressed_x_h3 = torch.round(x_h3)
        compressed_x_h4 = torch.round(x_h4)
        compressed_x_h5 = torch.round(x_h5)
        compressed_x_h6 = torch.round(x_h6)
        compressed_x_h7 = torch.round(x_h7)
        compressed_x_h8 = torch.round(x_h8)

        comp_x_l_all = torch.stack([
            compressed_x_l1, compressed_x_l2, compressed_x_l3, compressed_x_l4,
            compressed_x_l5, compressed_x_l6, compressed_x_l7, compressed_x_l8
        ], dim=1)
        
        comp_x_h_all = torch.stack([
            compressed_x_h1, compressed_x_h2, compressed_x_h3, compressed_x_h4,
            compressed_x_h5, compressed_x_h6, compressed_x_h7, compressed_x_h8
        ], dim=1)
        
        comp_x_l_folded = comp_x_l_all.reshape(B * T, -1, x_l1.size(2), x_l1.size(3))
        comp_x_h_folded = comp_x_h_all.reshape(B * T, -1, x_h1.size(2), x_h1.size(3))

        sate_com_l_folded, sate_com_h_folded = self._chunked_forward(
            self.comp_Decoder, comp_x_l_folded, comp_x_h_folded, chunks=16)

        def _forward_comp_z_block(x):
            with torch.no_grad():
                comp_z_raw = self.comp_Encoder(x)              # [B,32,Hc,Wc]
                comp_z_raw = self.quant_conv_l(comp_z_raw)
                pre_posterior = DiagonalGaussianDistribution(comp_z_raw)
                z_pre = pre_posterior.sample()                 # [B,16,Hc,Wc]
                # dec_z = self.post_quant_conv_l(z_pre)          # [B, 16, Hc, Wc]
                return z_pre

        latent_z_folded = self._chunked_forward(_forward_comp_z_block, input_folded, chunks=16, use_checkpoint=False)       
        mid_hl_out = self._chunked_forward(self.Decoder, sate_com_l_folded, sate_com_h_folded, chunks=16)

        return mid_hl_out, latent_z_folded
        

    @torch.no_grad()
    def decode(self, z, hint):
        mid_feature = torch.cat([hint, z], dim=1) # Shape: [B * T, C, H, W]
        return self.post_decoder(mid_feature)