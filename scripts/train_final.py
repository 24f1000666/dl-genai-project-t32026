import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import pandas as pd
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Tere chote modules yahan import ho rahe hain!
from datasets import SurfaceAnomalyDataset, get_combo_str
from models import get_unetpp_efficientnet, get_deeplabv3p_resnet34, get_unet_resnet34
from losses import CompoundLoss
from optimization import get_bounded_sqrt_sampler, get_warmup_cosine_scheduler

def main():
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BASE_PATH = '/kaggle/input/competitions/industrial-surface-defect-detection/public'
    
    # Data Split
    df = pd.read_csv(os.path.join(BASE_PATH, 'train.csv'))
    df_pivot = df.pivot(index='image_id', columns='defect_type', values='mask_rle').reset_index().fillna(" ")
    df_pivot['image_path'] = df_pivot['image_id'].apply(lambda x: os.path.join(BASE_PATH, 'train', f"{x}.jpg"))
    df_pivot['combo'] = df_pivot.apply(get_combo_str, axis=1)
    
    # ... (stratification logic) ...
    train_df, val_df = train_test_split(df_pivot, test_size=0.15, random_state=42)
    
    # Using your modular sampler
    sampler = get_bounded_sqrt_sampler(train_df)
    
    # Transforms & Loaders
    train_tf = A.Compose([A.HorizontalFlip(p=0.5), A.Normalize(), ToTensorV2()])
    train_loader = DataLoader(SurfaceAnomalyDataset(train_df, train_tf), batch_size=32, sampler=sampler)
    
    # Using your modular model and loss
    model = get_deeplabv3p_resnet34().to(device)
    criterion = CompoundLoss(smooth=1.0)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    
    # Using your modular scheduler
    scheduler = get_warmup_cosine_scheduler(optimizer, warmup_steps=len(train_loader), total_steps=12*len(train_loader))
    
    # Training Loop
    model.train()
    for epoch in range(12):
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), masks)
            loss.backward()
            optimizer.step()
            scheduler.step()
        print(f"Epoch {epoch+1} Complete")

if __name__ == "__main__":
    main()