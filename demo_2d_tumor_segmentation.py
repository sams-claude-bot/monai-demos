#!/usr/bin/env python3
"""
MONAI Demo: 2D Tumor Segmentation
=================================
This demo shows how to train a 2D UNet for tumor/lesion segmentation
using synthetic brain MRI-like data.

Features demonstrated:
- 2D medical image transforms
- UNet architecture for 2D segmentation
- Dice loss for binary segmentation
- Data augmentation (rotation, flipping, intensity shifts)
- GPU acceleration with RTX 3090

Usage:
    python demo_2d_tumor_segmentation.py [--epochs N] [--samples N]
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image

# MONAI imports
from monai.config import print_config
from monai.data import DataLoader, Dataset, decollate_batch
from monai.losses import DiceLoss, DiceCELoss
from monai.metrics import DiceMetric
from monai.networks.nets import UNet
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    RandFlipd,
    RandRotate90d,
    RandAffined,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandAdjustContrastd,
    ScaleIntensityd,
    AsDiscrete,
)
from monai.utils import set_determinism


def create_synthetic_tumor_data(num_samples=100, output_dir=None, img_size=128):
    """
    Create synthetic 2D brain MRI-like images with tumors.
    Simulates T1-weighted MRI appearance with tumor lesions.
    """
    if output_dir is None:
        import tempfile
        output_dir = tempfile.mkdtemp()
    
    output_dir = Path(output_dir)
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels").mkdir(parents=True, exist_ok=True)
    
    data_list = []
    print(f"Generating {num_samples} synthetic 2D tumor images...")
    
    for i in tqdm(range(num_samples)):
        # Create brain-like background
        image = np.zeros((img_size, img_size), dtype=np.float32)
        label = np.zeros((img_size, img_size), dtype=np.float32)
        
        # Create brain shape (ellipse)
        center = (img_size // 2, img_size // 2)
        y, x = np.ogrid[:img_size, :img_size]
        brain_mask = ((x - center[0])**2 / (img_size*0.4)**2 + 
                      (y - center[1])**2 / (img_size*0.35)**2) < 1
        
        # Fill brain with tissue intensities
        # Gray matter (outer ring)
        gray_matter = brain_mask & (
            ((x - center[0])**2 / (img_size*0.35)**2 + 
             (y - center[1])**2 / (img_size*0.30)**2) > 0.7
        )
        # White matter (inner)
        white_matter = brain_mask & ~gray_matter
        
        image[gray_matter] = 0.6 + np.random.randn(np.sum(gray_matter)) * 0.05
        image[white_matter] = 0.8 + np.random.randn(np.sum(white_matter)) * 0.05
        
        # Add ventricles (dark central region)
        ventricle_mask = (((x - center[0])**2 / (img_size*0.08)**2 + 
                          (y - center[1])**2 / (img_size*0.15)**2) < 1)
        image[ventricle_mask] = 0.1 + np.random.randn(np.sum(ventricle_mask)) * 0.02
        
        # Add tumor(s) - 1-3 tumors per image
        num_tumors = np.random.randint(1, 4)
        for _ in range(num_tumors):
            # Random tumor location (within brain, avoiding center)
            angle = np.random.uniform(0, 2 * np.pi)
            distance = np.random.uniform(img_size * 0.15, img_size * 0.30)
            tumor_center_x = int(center[0] + distance * np.cos(angle))
            tumor_center_y = int(center[1] + distance * np.sin(angle))
            
            # Random tumor size
            tumor_radius = np.random.randint(5, 15)
            
            # Create tumor mask (slightly irregular shape)
            tumor_mask = np.zeros((img_size, img_size), dtype=bool)
            for dx in range(-tumor_radius-2, tumor_radius+3):
                for dy in range(-tumor_radius-2, tumor_radius+3):
                    tx, ty = tumor_center_x + dx, tumor_center_y + dy
                    if 0 <= tx < img_size and 0 <= ty < img_size:
                        # Add some irregularity
                        effective_radius = tumor_radius * (1 + 0.2 * np.sin(4 * np.arctan2(dy, dx)))
                        if dx**2 + dy**2 < effective_radius**2:
                            if brain_mask[ty, tx]:  # Only within brain
                                tumor_mask[ty, tx] = True
            
            # Tumor appearance (brighter than normal tissue with heterogeneous intensity)
            if np.any(tumor_mask):
                # Core (necrotic center - darker)
                core_mask = tumor_mask.copy()
                eroded = np.zeros_like(tumor_mask)
                # Simple erosion
                for dx in [-1, 0, 1]:
                    for dy in [-1, 0, 1]:
                        eroded |= np.roll(np.roll(~tumor_mask, dx, axis=0), dy, axis=1)
                core_mask = tumor_mask & ~eroded
                
                # Enhancing rim (bright)
                rim_mask = tumor_mask & ~core_mask
                
                image[rim_mask] = 1.0 + np.random.randn(np.sum(rim_mask)) * 0.05
                image[core_mask] = 0.4 + np.random.randn(np.sum(core_mask)) * 0.1
                
                label[tumor_mask] = 1.0
        
        # Add some noise
        image += np.random.randn(img_size, img_size) * 0.02
        image = np.clip(image, 0, 1)
        
        # Add slight intensity bias field (realistic MRI artifact)
        bias_x = np.linspace(0.9, 1.1, img_size)
        bias_y = np.linspace(0.95, 1.05, img_size)
        bias_field = np.outer(bias_y, bias_x)
        image = image * bias_field
        image = np.clip(image, 0, 1)
        
        # Save as numpy files
        img_path = output_dir / "images" / f"image_{i:04d}.npy"
        lbl_path = output_dir / "labels" / f"label_{i:04d}.npy"
        np.save(img_path, image)
        np.save(lbl_path, label)
        
        data_list.append({"image": str(img_path), "label": str(lbl_path)})
    
    return data_list


def get_transforms(train=True, img_size=128):
    """Get training or validation transforms."""
    if train:
        return Compose([
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            ScaleIntensityd(keys=["image"]),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
            RandAffined(
                keys=["image", "label"],
                prob=0.5,
                rotate_range=(0.2, 0.2),
                scale_range=(0.1, 0.1),
                mode=("bilinear", "nearest"),
            ),
            RandGaussianNoised(keys=["image"], prob=0.3, mean=0.0, std=0.05),
            RandAdjustContrastd(keys=["image"], prob=0.3, gamma=(0.8, 1.2)),
            EnsureTyped(keys=["image", "label"]),
        ])
    else:
        return Compose([
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            ScaleIntensityd(keys=["image"]),
            EnsureTyped(keys=["image", "label"]),
        ])


def train_model(train_data, val_data, device, num_epochs=50):
    """Train the 2D UNet model for tumor segmentation."""
    
    # Create datasets and dataloaders
    train_ds = Dataset(data=train_data, transform=get_transforms(train=True))
    val_ds = Dataset(data=val_data, transform=get_transforms(train=False))
    
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=4)
    
    # Create model (2D UNet)
    model = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=2,  # Background + Tumor
        channels=(32, 64, 128, 256, 512),
        strides=(2, 2, 2, 2),
        num_res_units=2,
        dropout=0.1,
    ).to(device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")
    
    # Loss and optimizer
    loss_function = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Metrics
    dice_metric = DiceMetric(include_background=False, reduction="mean")
    post_pred = AsDiscrete(argmax=True, to_onehot=2)
    post_label = AsDiscrete(to_onehot=2)
    
    # Training loop
    best_metric = -1
    best_epoch = -1
    train_losses = []
    val_metrics = []
    
    print(f"\n{'='*60}")
    print(f"Training 2D Tumor Segmentation UNet")
    print(f"Device: {device}")
    print(f"Epochs: {num_epochs}")
    print(f"{'='*60}\n")
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        step = 0
        
        progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False)
        for batch_data in progress:
            step += 1
            inputs = batch_data["image"].to(device)
            labels = batch_data["label"].to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")
        
        epoch_loss /= step
        train_losses.append(epoch_loss)
        scheduler.step()
        
        # Validation every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == num_epochs - 1:
            model.eval()
            with torch.no_grad():
                for val_data_batch in val_loader:
                    val_inputs = val_data_batch["image"].to(device)
                    val_labels = val_data_batch["label"].to(device)
                    
                    val_outputs = model(val_inputs)
                    
                    val_outputs = [post_pred(i) for i in decollate_batch(val_outputs)]
                    val_labels_list = [post_label(i) for i in decollate_batch(val_labels)]
                    dice_metric(y_pred=val_outputs, y=val_labels_list)
                
                metric = dice_metric.aggregate().item()
                dice_metric.reset()
                val_metrics.append(metric)
                
                marker = ""
                if metric > best_metric:
                    best_metric = metric
                    best_epoch = epoch + 1
                    marker = " ★ New Best!"
                
                print(f"Epoch {epoch+1:3d}/{num_epochs} | "
                      f"Loss: {epoch_loss:.4f} | "
                      f"Val Dice: {metric:.4f} | "
                      f"LR: {scheduler.get_last_lr()[0]:.6f}{marker}")
        else:
            print(f"Epoch {epoch+1:3d}/{num_epochs} | Loss: {epoch_loss:.4f}")
    
    return model, train_losses, val_metrics, best_metric, best_epoch


def visualize_results(model, val_data, device, output_path="2d_tumor_results.png", num_samples=6):
    """Visualize tumor segmentation results."""
    
    model.eval()
    val_ds = Dataset(data=val_data[:num_samples], transform=get_transforms(train=False))
    
    fig, axes = plt.subplots(3, num_samples, figsize=(num_samples * 3, 9))
    
    with torch.no_grad():
        for idx in range(min(num_samples, len(val_ds))):
            sample = val_ds[idx]
            image = sample["image"].unsqueeze(0).to(device)
            label = sample["label"]
            
            output = model(image)
            pred = torch.argmax(output, dim=1).cpu().numpy()[0]
            
            # Plot
            axes[0, idx].imshow(image[0, 0].cpu(), cmap='gray')
            axes[0, idx].set_title(f'Input MRI', fontsize=10)
            axes[0, idx].axis('off')
            
            # Overlay ground truth
            axes[1, idx].imshow(image[0, 0].cpu(), cmap='gray')
            mask = label[0].numpy()
            masked = np.ma.masked_where(mask < 0.5, mask)
            axes[1, idx].imshow(masked, cmap='Reds', alpha=0.6, vmin=0, vmax=1)
            axes[1, idx].set_title('Ground Truth', fontsize=10)
            axes[1, idx].axis('off')
            
            # Overlay prediction
            axes[2, idx].imshow(image[0, 0].cpu(), cmap='gray')
            pred_masked = np.ma.masked_where(pred < 0.5, pred)
            axes[2, idx].imshow(pred_masked, cmap='Blues', alpha=0.6, vmin=0, vmax=1)
            axes[2, idx].set_title('Prediction', fontsize=10)
            axes[2, idx].axis('off')
    
    axes[0, 0].set_ylabel('Input', fontsize=12)
    axes[1, 0].set_ylabel('Ground Truth\n(Red)', fontsize=12)
    axes[2, 0].set_ylabel('Prediction\n(Blue)', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"\nResults visualization saved to: {output_path}")


def visualize_predictions_with_overlay(model, val_data, device, output_path="2d_tumor_overlay.png"):
    """Create a detailed overlay visualization for a single case."""
    
    model.eval()
    val_ds = Dataset(data=val_data[:1], transform=get_transforms(train=False))
    sample = val_ds[0]
    
    with torch.no_grad():
        image = sample["image"].unsqueeze(0).to(device)
        label = sample["label"]
        
        output = model(image)
        prob = F.softmax(output, dim=1)[0, 1].cpu().numpy()  # Tumor probability
        pred = torch.argmax(output, dim=1).cpu().numpy()[0]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Original image
    im0 = axes[0, 0].imshow(image[0, 0].cpu(), cmap='gray')
    axes[0, 0].set_title('Original MRI', fontsize=14)
    axes[0, 0].axis('off')
    
    # Ground truth overlay
    axes[0, 1].imshow(image[0, 0].cpu(), cmap='gray')
    gt_mask = label[0].numpy()
    gt_overlay = np.zeros((*gt_mask.shape, 4))
    gt_overlay[gt_mask > 0.5] = [1, 0, 0, 0.5]  # Red
    axes[0, 1].imshow(gt_overlay)
    axes[0, 1].set_title('Ground Truth (Red)', fontsize=14)
    axes[0, 1].axis('off')
    
    # Prediction overlay
    axes[0, 2].imshow(image[0, 0].cpu(), cmap='gray')
    pred_overlay = np.zeros((*pred.shape, 4))
    pred_overlay[pred > 0.5] = [0, 0, 1, 0.5]  # Blue
    axes[0, 2].imshow(pred_overlay)
    axes[0, 2].set_title('Prediction (Blue)', fontsize=14)
    axes[0, 2].axis('off')
    
    # Probability map
    im1 = axes[1, 0].imshow(prob, cmap='hot', vmin=0, vmax=1)
    axes[1, 0].set_title('Tumor Probability', fontsize=14)
    axes[1, 0].axis('off')
    plt.colorbar(im1, ax=axes[1, 0], fraction=0.046)
    
    # Comparison overlay (True Positive, False Positive, False Negative)
    axes[1, 1].imshow(image[0, 0].cpu(), cmap='gray')
    comparison = np.zeros((*pred.shape, 4))
    tp = (pred > 0.5) & (gt_mask > 0.5)  # True Positive - Green
    fp = (pred > 0.5) & (gt_mask <= 0.5)  # False Positive - Red
    fn = (pred <= 0.5) & (gt_mask > 0.5)  # False Negative - Yellow
    comparison[tp] = [0, 1, 0, 0.6]
    comparison[fp] = [1, 0, 0, 0.6]
    comparison[fn] = [1, 1, 0, 0.6]
    axes[1, 1].imshow(comparison)
    axes[1, 1].set_title('TP (Green) / FP (Red) / FN (Yellow)', fontsize=14)
    axes[1, 1].axis('off')
    
    # Contour comparison
    axes[1, 2].imshow(image[0, 0].cpu(), cmap='gray')
    if gt_mask.max() > 0:
        axes[1, 2].contour(gt_mask, levels=[0.5], colors=['red'], linewidths=2)
    if pred.max() > 0:
        axes[1, 2].contour(pred, levels=[0.5], colors=['blue'], linewidths=2)
    axes[1, 2].set_title('Contours: GT (Red) vs Pred (Blue)', fontsize=14)
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Detailed overlay saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="MONAI 2D Tumor Segmentation Demo")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--samples", type=int, default=200, help="Number of synthetic samples")
    parser.add_argument("--output-dir", type=str, default="./monai_2d_demo",
                        help="Output directory for data and results")
    args = parser.parse_args()
    
    # Setup
    print("\n" + "="*60)
    print("MONAI 2D Tumor Segmentation Demo")
    print("="*60)
    
    print("\nMONAI Configuration:")
    print_config()
    
    set_determinism(seed=42)
    
    # Device selection
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print(f"\n✓ Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("\n⚠ No GPU found, using CPU (training will be slow)")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate synthetic data
    data_dir = output_dir / "data"
    data_list = create_synthetic_tumor_data(
        num_samples=args.samples, 
        output_dir=data_dir,
        img_size=128
    )
    
    # Split data (80/20)
    split_idx = int(len(data_list) * 0.8)
    train_data = data_list[:split_idx]
    val_data = data_list[split_idx:]
    
    print(f"\nDataset: {len(train_data)} training, {len(val_data)} validation")
    print(f"Image size: 128x128")
    print(f"Task: Binary tumor segmentation")
    
    # Train model
    model, train_losses, val_metrics, best_metric, best_epoch = train_model(
        train_data, val_data, device, num_epochs=args.epochs
    )
    
    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"Best Dice Score: {best_metric:.4f} (epoch {best_epoch})")
    print(f"{'='*60}")
    
    # Save model
    model_path = output_dir / "2d_tumor_unet.pth"
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to: {model_path}")
    
    # Visualizations
    visualize_results(model, val_data, device, 
                     output_path=str(output_dir / "2d_tumor_results.png"))
    
    visualize_predictions_with_overlay(model, val_data, device,
                                       output_path=str(output_dir / "2d_tumor_overlay.png"))
    
    # Plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(train_losses, 'b-', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training Loss', fontsize=14)
    ax1.grid(True, alpha=0.3)
    
    val_epochs = list(range(5, len(train_losses)+1, 5))
    if len(val_epochs) < len(val_metrics):
        val_epochs.append(len(train_losses))
    ax2.plot(val_epochs[:len(val_metrics)], val_metrics, 'g-o', linewidth=2, markersize=8)
    ax2.axhline(y=best_metric, color='r', linestyle='--', label=f'Best: {best_metric:.4f}')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Dice Score', fontsize=12)
    ax2.set_title('Validation Dice Score', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "training_curves.png", dpi=150, facecolor='white')
    plt.close()
    print(f"Training curves saved to: {output_dir / 'training_curves.png'}")
    
    print(f"\n{'='*60}")
    print("All outputs saved to:", output_dir)
    print("="*60)


if __name__ == "__main__":
    main()
