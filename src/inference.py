import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import (
    DEFECT_CLASSES,
    SurfaceAnomalyDataset,
    get_transforms,
    rle_encode,
)
from models import get_segmentation_model

DEFAULT_THRESHOLDS = {
    "defect_a": {"tau": 0.40, "peak": 0.45, "min_area": 90},
    "defect_b": {"tau": 0.40, "peak": 0.45, "min_area": 60},
    "defect_c": {"tau": 0.38, "peak": 0.45, "min_area": 260},
    "defect_d": {"tau": 0.36, "peak": 0.45, "min_area": 280},
}


def predict_with_4view_tta(model, images):
    """4-view Test-Time Augmentation: Original, H-flip, V-flip, HV-flip."""
    p_orig = torch.sigmoid(torch.clamp(model(images), -15.0, 15.0))

    p_h = torch.flip(
        torch.sigmoid(torch.clamp(model(torch.flip(images, dims=[3])), -15.0, 15.0)),
        dims=[3],
    )
    p_v = torch.flip(
        torch.sigmoid(torch.clamp(model(torch.flip(images, dims=[2])), -15.0, 15.0)),
        dims=[2],
    )
    p_hv = torch.flip(
        torch.sigmoid(torch.clamp(model(torch.flip(images, dims=[2, 3])), -15.0, 15.0)),
        dims=[2, 3],
    )
    return 0.25 * (p_orig + p_h + p_v + p_hv)


def run_ensemble_inference(
    unetpp_ckpt,
    fpn_ckpt,
    base_path,
    output_csv="submission.csv",
    thresholds=None,
    use_tta=False,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    thresholds = thresholds or DEFAULT_THRESHOLDS

    unetpp = get_segmentation_model("unetplusplus", "efficientnet-b3", encoder_weights=None)
    unetpp.load_state_dict(torch.load(unetpp_ckpt, map_location=device))
    unetpp.to(device).eval()

    fpn = get_segmentation_model("fpn", "efficientnet-b3", encoder_weights=None)
    fpn.load_state_dict(torch.load(fpn_ckpt, map_location=device))
    fpn.to(device).eval()

    sub_template = pd.read_csv(os.path.join(base_path, "sample_submission.csv"))
    test_ids = sub_template["image_id"].iloc[0::4].values
    test_df = pd.DataFrame({
        "image_id": test_ids,
        "image_path": [os.path.join(base_path, "test", f"{img_id}.jpg") for img_id in test_ids],
    })

    _, val_tf = get_transforms()
    loader = DataLoader(
        SurfaceAnomalyDataset(test_df, transforms=val_tf, is_test=True),
        batch_size=8,
        shuffle=False,
    )

    final_rles = []
    with torch.inference_mode():
        for images, _, border_masks in tqdm(loader, desc="Ensemble Test Inference"):
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                if use_tta:
                    p_u = predict_with_4view_tta(unetpp, images)
                    p_f = predict_with_4view_tta(fpn, images)
                else:
                    p_u = torch.sigmoid(torch.clamp(unetpp(images), -15.0, 15.0))
                    p_f = torch.sigmoid(torch.clamp(fpn(images), -15.0, 15.0))
                probs = (0.60 * p_u + 0.40 * p_f).cpu().numpy()

            b_masks = border_masks.numpy()
            for i in range(probs.shape[0]):
                for c_i, d_name in enumerate(DEFECT_CLASSES):
                    cfg = thresholds[d_name]
                    pc = probs[i, c_i].copy()
                    pc[b_masks[i]] = 0.0
                    if pc.max() < cfg["peak"]:
                        final_rles.append(" ")
                    else:
                        mask = (pc >= cfg["tau"]).astype(np.uint8)
                        final_rles.append(rle_encode(mask) if mask.sum() >= cfg["min_area"] else " ")

    df_sub = sub_template[["ID", "image_id", "defect_type"]].copy()
    df_sub["mask_rle"] = final_rles
    df_sub.to_csv(output_csv, index=False)
    print(f"Saved {output_csv} ({len(df_sub)} rows).")


if __name__ == "__main__":
    print("Ensemble inference module ready. Call run_ensemble_inference(...) with checkpoint paths.")