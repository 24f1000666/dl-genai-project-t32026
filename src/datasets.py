import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMG_HEIGHT = 128
IMG_WIDTH = 800
DEFECT_CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]


def rle_decode(rle_str, shape=(IMG_HEIGHT, IMG_WIDTH)):
    if pd.isna(rle_str) or str(rle_str).strip() == "":
        return np.zeros(shape, dtype=np.uint8)

    tokens = str(rle_str).strip().split()
    starts = np.asarray(tokens[0::2], dtype=int) - 1
    lengths = np.asarray(tokens[1::2], dtype=int)
    ends = np.minimum(starts + lengths, shape[0] * shape[1])

    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        flat[max(lo, 0):hi] = 1
    return flat.reshape(shape, order="F")


def rle_encode(mask):
    if mask.sum() == 0:
        return " "

    pixels = mask.flatten(order="F")
    padded = np.concatenate([[0], pixels, [0]])
    runs = np.where(padded[1:] != padded[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


def compute_rle_area(rle_str):
    if pd.isna(rle_str) or str(rle_str).strip() == "":
        return 0
    tokens = str(rle_str).strip().split()
    return sum(int(x) for x in tokens[1::2])


def load_3ch_steel_image(img_path):
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    clahe_iso = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_aniso = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(4, 16))

    ch_clahe = clahe_iso.apply(gray)
    ch_fine = clahe_aniso.apply(gray)

    grad_x = cv2.convertScaleAbs(cv2.Sobel(ch_clahe, cv2.CV_16S, 1, 0, ksize=3))
    grad_y = cv2.convertScaleAbs(cv2.Sobel(ch_clahe, cv2.CV_16S, 0, 1, ksize=3))
    abs_grad = cv2.addWeighted(grad_x, 0.5, grad_y, 0.5, 0)
    ch_texture = cv2.addWeighted(ch_fine, 0.75, abs_grad, 0.25, 0)

    return np.stack([gray, ch_clahe, ch_texture], axis=-1)


def prepare_pivoted_dataframe(train_csv_path, img_dir):
    raw_df = pd.read_csv(train_csv_path).fillna(" ")
    df_pivot = raw_df.pivot(
        index="image_id",
        columns="defect_type",
        values="mask_rle"
    ).reset_index().fillna(" ")

    df_pivot["image_path"] = df_pivot["image_id"].apply(
        lambda x: os.path.join(img_dir, f"{x}.jpg")
    )

    for c in DEFECT_CLASSES:
        df_pivot[f"{c}_area"] = df_pivot[c].apply(compute_rle_area)
        df_pivot[f"{c}_present"] = (df_pivot[f"{c}_area"] > 0).astype(int)

    def make_combo(row):
        active = [c for c in DEFECT_CLASSES if row[f"{c}_present"] == 1]
        return "+".join(active) if active else "clean"

    df_pivot["combo_label"] = df_pivot.apply(make_combo, axis=1)
    return df_pivot


def get_transforms():
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    val_transform = A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    return train_transform, val_transform


class SurfaceAnomalyDataset(Dataset):
    def __init__(self, df, transforms=None, is_test=False):
        self.df = df.reset_index(drop=True)
        self.transforms = transforms
        self.is_test = is_test

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = load_3ch_steel_image(row["image_path"])

        if self.is_test:
            border_mask = (image[:, :, 0] <= 5)
            if self.transforms is not None:
                image = self.transforms(image=image)["image"]
            return image, row["image_id"], border_mask

        masks = np.zeros((IMG_HEIGHT, IMG_WIDTH, len(DEFECT_CLASSES)), dtype=np.float32)
        for i, defect in enumerate(DEFECT_CLASSES):
            rle = str(row[defect]).strip()
            if rle != "":
                masks[:, :, i] = rle_decode(rle, (IMG_HEIGHT, IMG_WIDTH))

        if self.transforms is not None:
            augmented = self.transforms(image=image, mask=masks)
            image = augmented["image"]
            masks = augmented["mask"].permute(2, 0, 1).float()
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            masks = torch.from_numpy(masks).permute(2, 0, 1).float()

        return image, masks