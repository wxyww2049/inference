from typing import Optional

import torch

class RunningAverage:    
    def __init__(self):
        self.total_sum = 0.0
        self.total_count = 0
    
    def update(self, batch_mean: float, batch_count: int):
        batch_sum = batch_mean * batch_count
        
        self.total_sum += batch_sum
        self.total_count += batch_count
    
    def get_average(self) -> float:
        if self.total_count == 0:
            return 0.0
        return self.total_sum / self.total_count

def calculation_psnr(pred, target, max_val: Optional[float] = None):
    mse = torch.mean((pred - target) ** 2)
    
    if max_val is None:
        psnr = - 10 * torch.log10(mse)
    else:
        psnr = 20 * torch.log10(max_val / torch.sqrt(mse))

    return psnr.item(), mse.item()