import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from datasets import SurfaceAnomalyDataset
from models import get_segmentation_model
import albumentations as A
from albumentations.pytorch import ToTensorV2

def apply_tta(model, images, device):
    """Applies 4-view Test-Time Augmentation (Original, Horizontal Flip, Vertical Flip) to boost score."""
    model.eval()
    with torch.no_grad():
        # 1. Original view prediction
        pred_orig = torch.sigmoid(model(images))
        
        # 2. Horizontal flip view prediction
        images_h = torch.flip(images, dims=[3])
        pred_h = torch.flip(torch.sigmoid(model(images_h)), dims=[3])
        
        # 3. Vertical flip view prediction
        images_v = torch.flip(images, dims=[2])
        pred_v = torch.flip(torch.sigmoid(model(images_v)), dims=[2])
        
        # Average probability maps across views
        final_pred = (pred_orig + pred_h + pred_v) / 3.0
    return final_pred

def run_standalone_inference(model_path, test_df, base_path):
    """Runs complete modular inference pipeline adhering to FAQ Q5 requirements."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading inference model on device: {device}")
    
    model = get_segmentation_model(architecture='unet', encoder_name='efficientnet-b3', in_channels=1, classes=1)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    transform = A.Compose([A.Normalize(), ToTensorV2()])
    dataset = SurfaceAnomalyDataset(test_df, transform=transform, is_test=True)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=False)
    
    all_predictions = []
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            preds = apply_tta(model, images, device)
            all_predictions.append(preds.cpu().numpy())
            
    print("Inference completed successfully using TTA.")
    return all_predictions

if __name__ == "__main__":
    print("Standalone inference script ready.")