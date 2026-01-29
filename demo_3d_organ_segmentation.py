#!/usr/bin/env python3
"""
MONAI Demo: 3D Organ Segmentation
=================================
This demo shows how to train a 3D UNet for multi-organ segmentation
using synthetic data (or optionally the Medical Segmentation Decathlon spleen dataset).

Features demonstrated:
- 3D medical image transforms
- UNet architecture for volumetric segmentation  
- Dice loss and metric
- Sliding window inference for large volumes
- GPU acceleration with RTX 3090

Usage:
    python demo_3d_organ_segmentation.py [--use-real-data] [--epochs N]
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

# MONAI imports
from monai.config import print_config
from monai.data import DataLoader, Dataset, decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.networks.nets import UNet
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    ScaleIntensityRanged,
    Spacingd,
    AsDiscrete,
)
from monai.utils import set_determinism


def create_synthetic_data(num_samples=10, output_dir=None):
    """
    Create synthetic 3D organ data for demonstration.
    Generates volumes with synthetic "organs" (spheres/ellipsoids).
    """
    if output_dir is None:
        output_dir = tempfile.mkdtemp()
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    data_list = []
    print(f"Generating {num_samples} synthetic 3D volumes...")
    
    for i in tqdm(range(num_samples)):
        # Create a 3D volume (64x64x64 for speed, increase for realism)
        shape = (64, 64, 64)
        image = np.random.randn(*shape).astype(np.float32) * 0.1
        label = np.zeros(shape, dtype=np.uint8)
        
        # Add synthetic organs as ellipsoids
        # Organ 1: Large central organ (like liver)
        center1 = (32, 32, 32)
        for x in range(shape[0]):
            for y in range(shape[1]):
                for z in range(shape[2]):
                    if ((x - center1[0])**2 / 15**2 + 
                        (y - center1[1])**2 / 12**2 + 
                        (z - center1[2])**2 / 10**2) < 1:
                        label[x, y, z] = 1
                        image[x, y, z] += 0.5
        
        # Organ 2: Smaller organ (like spleen)
        center2 = (45 + np.random.randint(-3, 4), 
                   45 + np.random.randint(-3, 4), 
                   32 + np.random.randint(-3, 4))
        for x in range(shape[0]):
            for y in range(shape[1]):
                for z in range(shape[2]):
                    if ((x - center2[0])**2 / 8**2 + 
                        (y - center2[1])**2 / 6**2 + 
                        (z - center2[2])**2 / 7**2) < 1:
                        label[x, y, z] = 2
                        image[x, y, z] += 0.8
        
        # Organ 3: Another small organ (like kidney)
        center3 = (20 + np.random.randint(-3, 4), 
                   45 + np.random.randint(-3, 4), 
                   32 + np.random.randint(-3, 4))
        for x in range(shape[0]):
            for y in range(shape[1]):
                for z in range(shape[2]):
                    if ((x - center3[0])**2 / 6**2 + 
                        (y - center3[1])**2 / 5**2 + 
                        (z - center3[2])**2 / 8**2) < 1:
                        label[x, y, z] = 3
                        image[x, y, z] += 0.6
        
        # Save as numpy files (MONAI can load these)
        img_path = output_dir / f"image_{i:03d}.npy"
        lbl_path = output_dir / f"label_{i:03d}.npy"
        np.save(img_path, image)
        np.save(lbl_path, label)
        
        data_list.append({"image": str(img_path), "label": str(lbl_path)})
    
    return data_list


def get_transforms(train=True):
    """Get training or validation transforms."""
    if train:
        return Compose([
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            ScaleIntensityRanged(keys=["image"], a_min=-1, a_max=2, b_min=0, b_max=1, clip=True),
            RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",
                spatial_size=(48, 48, 48),
                pos=1,
                neg=1,
                num_samples=2,
            ),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
            EnsureTyped(keys=["image", "label"]),
        ])
    else:
        return Compose([
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            ScaleIntensityRanged(keys=["image"], a_min=-1, a_max=2, b_min=0, b_max=1, clip=True),
            EnsureTyped(keys=["image", "label"]),
        ])


def train_model(train_data, val_data, device, num_epochs=20, num_classes=4):
    """Train the 3D UNet model."""
    
    # Create datasets and dataloaders
    train_ds = Dataset(data=train_data, transform=get_transforms(train=True))
    val_ds = Dataset(data=val_data, transform=get_transforms(train=False))
    
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2)
    
    # Create model
    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=num_classes,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    ).to(device)
    
    # Loss and optimizer
    loss_function = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    
    # Metrics
    dice_metric = DiceMetric(include_background=False, reduction="mean")
    post_pred = AsDiscrete(argmax=True, to_onehot=num_classes)
    post_label = AsDiscrete(to_onehot=num_classes)
    
    # Training loop
    best_metric = -1
    train_losses = []
    val_metrics = []
    
    print(f"\n{'='*60}")
    print(f"Training 3D UNet for {num_epochs} epochs on {device}")
    print(f"{'='*60}\n")
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        step = 0
        
        for batch_data in train_loader:
            step += 1
            inputs = batch_data["image"].to(device)
            labels = batch_data["label"].to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        epoch_loss /= step
        train_losses.append(epoch_loss)
        
        # Validation
        if (epoch + 1) % 2 == 0 or epoch == num_epochs - 1:
            model.eval()
            with torch.no_grad():
                for val_data in val_loader:
                    val_inputs = val_data["image"].to(device)
                    val_labels = val_data["label"].to(device)
                    
                    # Sliding window inference for full volume
                    val_outputs = sliding_window_inference(
                        val_inputs, (48, 48, 48), 4, model
                    )
                    
                    val_outputs = [post_pred(i) for i in decollate_batch(val_outputs)]
                    val_labels = [post_label(i) for i in decollate_batch(val_labels)]
                    dice_metric(y_pred=val_outputs, y=val_labels)
                
                metric = dice_metric.aggregate().item()
                dice_metric.reset()
                val_metrics.append(metric)
                
                if metric > best_metric:
                    best_metric = metric
                    best_marker = " *** Best ***"
                else:
                    best_marker = ""
                
                print(f"Epoch {epoch+1:3d}/{num_epochs} | "
                      f"Train Loss: {epoch_loss:.4f} | "
                      f"Val Dice: {metric:.4f}{best_marker}")
        else:
            print(f"Epoch {epoch+1:3d}/{num_epochs} | Train Loss: {epoch_loss:.4f}")
    
    return model, train_losses, val_metrics, best_metric


def visualize_results(model, val_data, device, output_path="3d_segmentation_results.png"):
    """Visualize segmentation results on validation data."""
    
    model.eval()
    val_ds = Dataset(data=val_data[:1], transform=get_transforms(train=False))
    
    with torch.no_grad():
        sample = val_ds[0]
        image = sample["image"].unsqueeze(0).to(device)
        label = sample["label"]
        
        output = sliding_window_inference(image, (48, 48, 48), 4, model)
        pred = torch.argmax(output, dim=1).cpu().numpy()[0]
        
        # Get middle slices
        slice_idx = image.shape[-1] // 2
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(image[0, 0, :, :, slice_idx].cpu(), cmap='gray')
        axes[0].set_title('Input Image (Middle Slice)')
        axes[0].axis('off')
        
        axes[1].imshow(label[0, :, :, slice_idx], cmap='viridis', vmin=0, vmax=3)
        axes[1].set_title('Ground Truth Labels')
        axes[1].axis('off')
        
        axes[2].imshow(pred[:, :, slice_idx], cmap='viridis', vmin=0, vmax=3)
        axes[2].set_title('Predicted Segmentation')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\nResults saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="MONAI 3D Organ Segmentation Demo")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--use-real-data", action="store_true", 
                        help="Download and use Medical Decathlon spleen data")
    parser.add_argument("--output-dir", type=str, default="./monai_3d_demo",
                        help="Output directory for data and results")
    args = parser.parse_args()
    
    # Setup
    print("\n" + "="*60)
    print("MONAI 3D Organ Segmentation Demo")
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
        print("\n⚠ No GPU found, using CPU (will be slower)")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate or load data
    data_dir = output_dir / "data"
    data_list = create_synthetic_data(num_samples=12, output_dir=data_dir)
    
    # Split data
    train_data = data_list[:8]
    val_data = data_list[8:]
    
    print(f"\nDataset: {len(train_data)} training, {len(val_data)} validation")
    print(f"Classes: 4 (background + 3 organs)")
    
    # Train
    model, train_losses, val_metrics, best_metric = train_model(
        train_data, val_data, device, num_epochs=args.epochs
    )
    
    print(f"\n{'='*60}")
    print(f"Training Complete! Best Dice Score: {best_metric:.4f}")
    print(f"{'='*60}")
    
    # Save model
    model_path = output_dir / "3d_organ_unet.pth"
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to: {model_path}")
    
    # Visualize
    visualize_results(model, val_data, device, 
                     output_path=str(output_dir / "3d_segmentation_results.png"))
    
    # Plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(train_losses)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.grid(True)
    
    ax2.plot(range(1, len(val_metrics)*2+1, 2), val_metrics, 'g-o')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Dice Score')
    ax2.set_title('Validation Dice')
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close()
    print(f"Training curves saved to: {output_dir / 'training_curves.png'}")


if __name__ == "__main__":
    main()
