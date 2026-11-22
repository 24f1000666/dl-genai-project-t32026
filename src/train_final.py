import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import wandb

from datasets import (
    IMG_HEIGHT,
    IMG_WIDTH,
    SurfaceAnomalyDataset,
    get_transforms,
    prepare_pivoted_dataframe,
)
from losses import HybridSegmentationLoss
from models import get_segmentation_model
from optimization import (
    get_bounded_sqrt_sampler,
    get_grad_scaler,
    get_optimizer_and_scheduler,
)

KAGGLE_PATH = "/kaggle/input/competitions/industrial-surface-defect-detection/public"
LOCAL_PATH = os.path.join("..", "data")


def evaluate_model(
    model,
    loader,
    criterion,
    device,
    tau_list=(0.40, 0.40, 0.38, 0.36),
    min_areas=(60, 40, 200, 180),
):
    model.eval()
    val_loss = 0.0
    fg_dices = [[], [], [], []]
    fp_fracs = [[], [], [], []]
    emp_hits = [0, 0, 0, 0]
    emp_tots = [0, 0, 0, 0]

    with torch.inference_mode():
        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            masks_gpu = masks.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = torch.clamp(model(images), -15.0, 15.0)
                loss = criterion(logits, masks_gpu)
                probs = torch.sigmoid(logits).cpu().numpy()

            val_loss += loss.item()
            gts = masks.numpy().astype(np.uint8)

            for b in range(probs.shape[0]):
                for c in range(4):
                    p_m = (probs[b, c] >= tau_list[c]).astype(np.uint8)
                    y_m = gts[b, c]
                    y_sum = int(y_m.sum())
                    p_sum = int(p_m.sum())

                    if p_sum < min_areas[c]:
                        p_sum = 0
                        inter = 0
                    else:
                        inter = int((p_m & y_m).sum())

                    if y_sum > 0:
                        dice = (2.0 * inter) / (p_sum + y_sum) if (p_sum + y_sum) > 0 else 0.0
                        fg_dices[c].append(dice)
                    else:
                        emp_tots[c] += 1
                        fp_fracs[c].append(p_sum / float(IMG_HEIGHT * IMG_WIDTH))
                        if p_sum == 0:
                            emp_hits[c] += 1

    per_class_comp, per_class_fg, per_class_emp = [], [], []
    for c in range(4):
        fg = float(np.mean(fg_dices[c])) if fg_dices[c] else 0.0
        fp = 1.0 - float(np.mean(fp_fracs[c])) if fp_fracs[c] else 1.0
        emp = float(emp_hits[c] / emp_tots[c]) if emp_tots[c] > 0 else 1.0
        per_class_fg.append(fg)
        per_class_emp.append(emp)
        per_class_comp.append(0.70 * fg + 0.20 * fp + 0.10 * emp)

    return {
        "val_loss": val_loss / max(len(loader), 1),
        "mean_fg_dice": float(np.mean(per_class_fg)),
        "mean_empty_acc": float(np.mean(per_class_emp)),
        "comp_score": float(np.mean(per_class_comp)),
    }


def train_model(model, model_name, train_loader, val_loader, device, epochs=4, lr=4.5e-4, max_batches=120):
    ckpt_path = f"{model_name}_best.pt"
    mode = "online" if os.environ.get("WANDB_API_KEY") else "offline"
    wandb.init(
        project="24f1000666-t32026",
        name=model_name,
        config={"architecture": model_name, "epochs": epochs, "lr": lr},
        mode=mode,
        reinit="finish_previous",
    )

    model.to(device)
    criterion = HybridSegmentationLoss().to(device)
    optimizer, scheduler = get_optimizer_and_scheduler(
        model, lr=lr, total_steps=epochs * max_batches
    )
    scaler = get_grad_scaler() if device.type == "cuda" else None
    best_score = -1.0

    for ep in range(epochs):
        model.train()
        train_loss = 0.0
        steps = 0

        for images, masks in tqdm(train_loader, total=max_batches, desc=f"{model_name} Ep {ep + 1}/{epochs}"):
            if steps >= max_batches:
                break
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, masks)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                optimizer.step()

            scheduler.step()
            train_loss += loss.item()
            steps += 1

        metrics = evaluate_model(model, val_loader, criterion, device)
        metrics["train_loss"] = train_loss / max(steps, 1)
        wandb.log(metrics)

        if metrics["comp_score"] > best_score:
            best_score = metrics["comp_score"]
            torch.save(model.state_dict(), ckpt_path)

    wandb.finish()
    return ckpt_path, best_score


def main(base_path=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_path = base_path or (KAGGLE_PATH if os.path.exists(KAGGLE_PATH) else LOCAL_PATH)

    df_pivot = prepare_pivoted_dataframe(
        os.path.join(base_path, "train.csv"),
        os.path.join(base_path, "train"),
    )

    combo_counts = df_pivot["combo_label"].value_counts()
    df_pivot["stratify_group"] = df_pivot["combo_label"].apply(
        lambda x: x if combo_counts[x] >= 2 else "rare_other"
    )

    train_df, val_df = train_test_split(
        df_pivot,
        test_size=0.15,
        stratify=df_pivot["stratify_group"],
        random_state=42,
    )

    train_tf, val_tf = get_transforms()
    train_loader = DataLoader(
        SurfaceAnomalyDataset(train_df, transforms=train_tf),
        batch_size=16,
        sampler=get_bounded_sqrt_sampler(train_df),
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        SurfaceAnomalyDataset(val_df, transforms=val_tf),
        batch_size=16,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
    )

    experiments = [
        ("scratch_unet_viva", get_segmentation_model("scratch"), 2, 5e-4, 80),
        ("unetpp_effb3_scse", get_segmentation_model("unetplusplus", "efficientnet-b3"), 4, 4.5e-4, 120),
        ("fpn_effb3", get_segmentation_model("fpn", "efficientnet-b3"), 4, 4.5e-4, 120),
    ]

    for name, model, epochs, lr, max_b in experiments:
        ckpt, score = train_model(model, name, train_loader, val_loader, device, epochs, lr, max_b)
        print(f"Saved {ckpt} | Best Val Competition Score: {score:.4f}")


if __name__ == "__main__":
    main()