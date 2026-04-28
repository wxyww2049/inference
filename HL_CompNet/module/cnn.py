import torch.nn as nn
import torch.nn.functional as F

from diffusers.models.normalization import RMSNorm

class Downsample2D(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 2):
        super().__init__()

        self.norm = RMSNorm(in_c, eps=1e-6)
        self.conv_act = nn.SiLU()
        self.conv = nn.Conv2d(
            in_c, out_c, kernel_size=3, stride=stride, padding=1,
        )
    
    def forward(self, hidden_states):
        hidden_states = self.norm(hidden_states.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.conv_act(self.conv(hidden_states))

class Upsample2D(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 2):
        super().__init__()

        self.norm = RMSNorm(in_c, eps=1e-6)
        self.conv_act = nn.SiLU()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)
    
    def forward(self, hidden_states):
        hidden_states = self.norm(hidden_states.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        hidden_states = F.interpolate(
            hidden_states, scale_factor=2.0, mode="nearest"
        )
        return self.conv_act(self.conv(hidden_states))
    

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