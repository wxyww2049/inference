import os
import json
from typing import Optional
from concurrent.futures import ThreadPoolExecutor

import rasterio
import torch
import numpy as np
from torch.utils.data import Dataset
from safetensors.torch import load_file

from ..utils.metadata import MetaData

class TiffTemporalDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        tiff_sub: str = "tiff",
        meta_sub: str = "meta",
        vector_sub_path: str = None,
    ):
        super().__init__()
        self.tiff_path = os.path.join(data_root, tiff_sub)
        self.meta_path = os.path.join(data_root, meta_sub)
        self.data = []
        
        for tiff_dir in os.listdir(self.tiff_path):
            self.data.append(tiff_dir)
        
        with open(
            os.path.join(self.meta_path, self.data[0], "0", "S2_2018_Annual.json"), 'r', encoding='utf-8'
        ) as f:
            metadata = json.load(f)
        metadata.pop("city", None)
        self.num_metadata = len(metadata)
        self.metadata_processor = MetaData(use_tensor=True)

        self.mean = np.array([
            1119.6354, 1227.1286, 1470.3043, 1527.0694, 1847.261, 2460.9781, 2681.9423, 2704.6166, 2805.2314, 2762.6705, 2462.4324, 1945.5621
        ]).reshape(-1, 1, 1)
        self.std = np.array([
            1010.6818, 1080.2514, 1135.9524, 1266.7546, 1221.8023, 1260.033, 1332.612, 1354.7592, 1370.1459, 1368.2299, 1283.9707, 1235.8979
        ]).reshape(-1, 1, 1)
        
        if vector_sub_path is None:
            self.vector_path = None
        else:
            self.vector_path = os.path.join(data_root, vector_sub_path)

    def __len__(self):
        return len(self.data)
    

    def load_tiff(self, tiff_file):
        out_freq_list = []

        for year in range(2018, 2026):
            with rasterio.open(os.path.join(self.tiff_path, tiff_file, f"S2_{year}_Annual.tif")) as src:
                freq_data = src.read() 
                freq_data = freq_data.astype(np.float32)
            # Fill in NaN value
            np.nan_to_num(freq_data, nan=0.0, copy=False)
            # Apply z-score normlization
            freq_data = (freq_data - self.mean) / self.std
            freq_data = torch.from_numpy(freq_data)
            out_freq_list.append(freq_data)
        
        return torch.stack(out_freq_list, dim=0)
        

    def load_metadata(self, json_path):
        out_meta_list = []

        for year in range(2018, 2026):
            with open(
                os.path.join(self.meta_path, json_path, f"S2_{year}_Annual.json"), 'r', encoding='utf-8'
            ) as f:
                metadata = json.load(f)
                out_meta = torch.tensor(
                    [float(metadata["lon"]), float(metadata["lat"]), float(metadata["gsd"]), float(metadata["year"])]
                )
                out_meta_list.append(out_meta)

        return torch.stack(out_meta_list, dim=0)
        

    def load_prompt_vector(self, vector_file):
        return load_file(os.path.join(self.vector_path, vector_file))["prompts"]


    def __getitem__(self, i):
        time_batch_dir = self.data[i]

        max_workers = 8
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            freq_data_out = list(executor.map(
                lambda p: self.load_tiff(p),
                [os.path.join(time_batch_dir, str(loc)) for loc in range(0, 16)],
                )
            )

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            metadata_out = list(executor.map(
                lambda p: self.load_metadata(p),
                [os.path.join(time_batch_dir, str(loc)) for loc in range(0, 16)]
                )
            )
        metadata_out = self.metadata_processor.normalize(torch.stack(metadata_out, dim=0))

        if self.vector_path is None:
            ...
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                prompt_out = list(executor.map(
                    lambda p: self.load_prompt_vector(p),
                    [os.path.join(time_batch_dir, f"{loc}.safetensors") for loc in range(0, 16)]
                    )
                )

        return {
            "freq": torch.stack(freq_data_out, dim=0),
            "prompts": prompt_out,
            "metadata": metadata_out,
        }

def collate_fn(examples):
    freq_data = torch.cat([example["freq"] for example in examples], dim=0)
    norm_metadata = torch.cat([example["metadata"] for example in examples], dim=0)

    return {
        "freq": freq_data,
        "prompts": [prompt for example in examples for prompt in example["prompts"]],
        "metadata": norm_metadata,
    }