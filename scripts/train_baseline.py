import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
import segmentation_models_pytorch.losses as smp_losses

def get_baseline_model():
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=4
    )
    return model

def train_baseline(train_loader, val_loader, epochs=5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_baseline_model().to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    bce_loss = nn.BCEWithLogitsLoss()
    dice_loss = smp_losses.DiceLoss(mode='multilabel', from_logits=True)
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, masks in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            logits = model(images)
            loss = 0.5 * bce_loss(logits, masks) + 0.5 * dice_loss(logits, masks)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} Completed. Loss: {running_loss/len(train_loader):.4f}")
        
    torch.save(model.state_dict(), "unet_baseline_m2.pt")
    return model