import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

def rle_decode(rle_str, shape=(128, 800)):
    if not rle_str or pd.isna(rle_str) or str(rle_str).strip() == "":
        return np.zeros(shape, dtype=np.uint8)
    tokens = [int(x) for x in str(rle_str).strip().split()]
    starts = np.asarray(tokens[0::2], dtype=int) - 1
    lengths = np.asarray(tokens[1::2], dtype=int)
    ends = np.minimum(starts + lengths, shape[0] * shape[1])
    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        flat[max(lo, 0):hi] = 1
    return flat.reshape(shape, order="F")

class SurfaceAnomalyDataset(Dataset):
    def __init__(self, df, transforms=None):
        self.df = df
        self.transforms = transforms
        self.defect_names = ["defect_a", "defect_b", "defect_c", "defect_d"]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = cv2.imread(row['image_path'], cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        masks = np.zeros((128, 800, 4), dtype=np.float32)
        for i, c in enumerate(self.defect_names):
            if str(row[c]).strip() != "":
                masks[:, :, i] = rle_decode(row[c], (128, 800))
                
        if self.transforms:
            aug = self.transforms(image=image, mask=masks)
            image = aug['image']
            masks = aug['mask'].permute(2, 0, 1).float()
            
        return image, masks