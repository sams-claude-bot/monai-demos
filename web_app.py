#!/usr/bin/env python3
"""
MONAI Segmentation Web Interface - with Real Demo Data
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from PIL import Image
import io
import nibabel as nib

import gradio as gr
from monai.networks.nets import UNet, SegResNet
from monai.inferers import SlidingWindowInferer

# Paths
MODEL_DIR = Path(__file__).parent
MODEL_2D = MODEL_DIR / "monai_2d_demo" / "2d_tumor_unet.pth"
MODEL_3D = MODEL_DIR / "monai_3d_demo" / "3d_organ_unet.pth"
BRATS_MODEL = MODEL_DIR / "models" / "brats_mri_segmentation" / "models" / "model.pt"
DEMO_DATA = MODEL_DIR / "demo_data" / "MedNIST"
DEMO_3D = MODEL_DIR / "demo_data" / "3d_samples"
BRAIN_TUMOR_DIR = MODEL_DIR / "demo_data" / "brain_tumor_samples"

# Global models
model_2d = None
model_3d = None
model_brats = None
brats_inferer = None
device = None

DEMO_CATEGORIES = {
    "HeadCT": "🧠 Head CT",
    "ChestCT": "🫁 Chest CT", 
    "AbdomenCT": "🏥 Abdomen CT",
    "BreastMRI": "💗 Breast MRI",
    "CXR": "📷 Chest X-Ray",
    "Hand": "✋ Hand X-Ray"
}


def load_models():
    global model_2d, model_3d, model_brats, brats_inferer, device
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if MODEL_2D.exists():
        model_2d = UNet(
            spatial_dims=2, in_channels=1, out_channels=2,
            channels=(32, 64, 128, 256, 512), strides=(2, 2, 2, 2),
            num_res_units=2, dropout=0.1,
        ).to(device)
        model_2d.load_state_dict(torch.load(MODEL_2D, map_location=device, weights_only=True))
        model_2d.eval()
        print("✓ 2D model loaded")
    
    if MODEL_3D.exists():
        model_3d = UNet(
            spatial_dims=3, in_channels=1, out_channels=4,
            channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2),
            num_res_units=2,
        ).to(device)
        model_3d.load_state_dict(torch.load(MODEL_3D, map_location=device, weights_only=True))
        model_3d.eval()
        print("✓ 3D model loaded")
    
    if BRATS_MODEL.exists():
        model_brats = SegResNet(
            blocks_down=[1, 2, 2, 4],
            blocks_up=[1, 1, 1],
            init_filters=16,
            in_channels=4,
            out_channels=3,
            dropout_prob=0.2,
        ).to(device)
        model_brats.load_state_dict(torch.load(BRATS_MODEL, map_location=device, weights_only=True))
        model_brats.eval()
        brats_inferer = SlidingWindowInferer(roi_size=[240, 240, 160], sw_batch_size=1, overlap=0.5)
        print("✓ BraTS model loaded (MONAI Model Zoo)")


def get_demo_images(category, count=10):
    cat_path = DEMO_DATA / category
    if not cat_path.exists():
        return []
    images = list(cat_path.glob("*.jpeg")) + list(cat_path.glob("*.png"))
    return random.sample(images, min(count, len(images)))


def load_3d_demo_volume():
    """Load the real 3D demo volume."""
    vol_path = DEMO_3D / "abdomen_ct_demo.nii.gz"
    label_path = DEMO_3D / "abdomen_ct_demo_labels.nii.gz"
    
    if vol_path.exists():
        volume = nib.load(str(vol_path)).get_fdata().astype(np.float32)
        labels = None
        if label_path.exists():
            labels = nib.load(str(label_path)).get_fdata().astype(np.uint8)
        return volume, labels
    return None, None


def get_brain_tumor_samples():
    """Get list of available brain tumor samples (just 2 for demo)."""
    if not BRAIN_TUMOR_DIR.exists():
        return []
    images = sorted((BRAIN_TUMOR_DIR / "images").glob("*.nii.gz"))
    return [img.stem.replace('.nii', '') for img in images]


def load_brain_tumor_sample(sample_name):
    """Load a single brain tumor MRI sample with its label."""
    img_path = BRAIN_TUMOR_DIR / "images" / f"{sample_name}.nii.gz"
    label_path = BRAIN_TUMOR_DIR / "labels" / f"{sample_name}.nii.gz"
    
    if not img_path.exists():
        return None, None
    
    # Brain tumor data has 4 modalities - load all
    volume = nib.load(str(img_path)).get_fdata().astype(np.float32)
    labels = None
    if label_path.exists():
        labels = nib.load(str(label_path)).get_fdata().astype(np.uint8)
    
    return volume, labels


def run_2d_inference(image_array):
    if model_2d is None:
        return None, None, "Model not loaded"
    
    if image_array.max() > 1:
        image_array = image_array / 255.0
    
    if len(image_array.shape) == 3:
        image_array = np.mean(image_array, axis=2)
    
    img_pil = Image.fromarray((image_array * 255).astype(np.uint8))
    img_pil = img_pil.resize((128, 128), Image.BILINEAR)
    image_array = np.array(img_pil) / 255.0
    
    tensor = torch.from_numpy(image_array.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model_2d(tensor)
        prob = torch.softmax(output, dim=1)[0, 1].cpu().numpy()
        pred = torch.argmax(output, dim=1)[0].cpu().numpy()
    
    return pred, prob, image_array


def run_3d_inference(volume):
    if model_3d is None:
        return None
    
    # Resize to 64x64x64 for model
    from scipy.ndimage import zoom
    
    original_shape = volume.shape
    scale = [64/s for s in original_shape]
    volume_resized = zoom(volume, scale, order=1)
    
    # Normalize
    volume_resized = (volume_resized - volume_resized.min()) / (volume_resized.max() - volume_resized.min() + 1e-8)
    
    tensor = torch.from_numpy(volume_resized.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model_3d(tensor)
        pred = torch.argmax(output, dim=1)[0].cpu().numpy()
    
    # Resize prediction back
    scale_back = [s/64 for s in original_shape]
    pred_full = zoom(pred.astype(np.float32), scale_back, order=0).astype(np.uint8)
    
    return pred_full


def create_2d_visualization(image, pred, prob):
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    
    axes[0, 0].imshow(image, cmap='gray')
    axes[0, 0].set_title('Input Image', fontsize=13, fontweight='bold')
    axes[0, 0].axis('off')
    
    rgb = np.stack([image, image, image], axis=-1)
    overlay = rgb.copy()
    overlay[pred > 0] = [0.2, 0.6, 1.0]
    blended = 0.6 * rgb + 0.4 * overlay
    axes[0, 1].imshow(blended)
    axes[0, 1].set_title('Detection Overlay', fontsize=13, fontweight='bold')
    axes[0, 1].axis('off')
    
    im = axes[0, 2].imshow(prob, cmap='hot', vmin=0, vmax=1)
    axes[0, 2].set_title('Detection Probability', fontsize=13, fontweight='bold')
    axes[0, 2].axis('off')
    plt.colorbar(im, ax=axes[0, 2], fraction=0.046)
    
    axes[1, 0].imshow(pred, cmap='Blues', vmin=0, vmax=1)
    axes[1, 0].set_title('Binary Prediction', fontsize=13, fontweight='bold')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(image, cmap='gray')
    if pred.max() > 0:
        axes[1, 1].contour(pred, levels=[0.5], colors=['cyan'], linewidths=2)
    axes[1, 1].set_title('Detection Contours', fontsize=13, fontweight='bold')
    axes[1, 1].axis('off')
    
    axes[1, 2].axis('off')
    detected_pixels = np.sum(pred > 0)
    coverage = 100 * detected_pixels / pred.size
    status = "⚠️ ANOMALY DETECTED" if detected_pixels > 0 else "✅ CLEAR"
    
    stats = f"""
    ━━━━━━━━━━━━━━━━━━━━━━━
         ANALYSIS RESULTS
    ━━━━━━━━━━━━━━━━━━━━━━━

    Status: {status}

    Detected: {detected_pixels:,} pixels
    Coverage: {coverage:.2f}%
    Max Conf: {prob.max():.1%}
    
    ━━━━━━━━━━━━━━━━━━━━━━━
    """
    axes[1, 2].text(0.1, 0.5, stats, transform=axes[1, 2].transAxes,
                    fontsize=11, verticalalignment='center', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='#f8f9fa', edgecolor='#dee2e6'))
    
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=130, bbox_inches='tight', facecolor='white')
    buf.seek(0)
    plt.close()
    return Image.open(buf)


def create_3d_visualization(volume, pred, gt_labels=None):
    """Create 3D visualization with real CT data."""
    # Normalize for display
    vol_display = (volume - volume.min()) / (volume.max() - volume.min() + 1e-8)
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    
    # Row labels
    row_labels = ['Input CT', 'Model Prediction', 'Ground Truth'] if gt_labels is not None else ['Input CT', 'Model Prediction', 'Legend']
    
    slices = [volume.shape[2]//4, volume.shape[2]//2, 3*volume.shape[2]//4]
    colors = {1: [1, 0, 0, 0.5], 2: [0, 1, 0, 0.5], 3: [0, 0, 1, 0.5], 4: [1, 1, 0, 0.5]}
    organ_names = {1: 'Liver', 2: 'Spleen', 3: 'R. Kidney', 4: 'L. Kidney'}
    
    for idx, s in enumerate(slices):
        # Input CT
        axes[0, idx].imshow(vol_display[:, :, s].T, cmap='gray', origin='lower')
        axes[0, idx].set_title(f'Slice {s}', fontsize=11)
        axes[0, idx].axis('off')
        
        # Model prediction overlay
        axes[1, idx].imshow(vol_display[:, :, s].T, cmap='gray', alpha=0.7, origin='lower')
        for c, color in colors.items():
            if c <= pred.max():
                mask = (pred[:, :, s] == c).T
                if mask.any():
                    overlay = np.zeros((*mask.shape, 4))
                    overlay[mask] = color
                    axes[1, idx].imshow(overlay, origin='lower')
        axes[1, idx].set_title(f'Prediction', fontsize=11)
        axes[1, idx].axis('off')
        
        # Ground truth or empty
        if gt_labels is not None:
            axes[2, idx].imshow(vol_display[:, :, s].T, cmap='gray', alpha=0.7, origin='lower')
            for c, color in colors.items():
                mask = (gt_labels[:, :, s] == c).T
                if mask.any():
                    overlay = np.zeros((*mask.shape, 4))
                    overlay[mask] = color
                    axes[2, idx].imshow(overlay, origin='lower')
            axes[2, idx].set_title(f'Ground Truth', fontsize=11)
            axes[2, idx].axis('off')
        else:
            axes[2, idx].axis('off')
    
    # Stats column
    for row in range(3):
        axes[row, 3].axis('off')
    
    # Volume info
    counts = {c: np.sum(pred == c) for c in range(5)}
    total = pred.size
    
    info_text = f"""
    3D CT SEGMENTATION
    ══════════════════
    
    Volume: {volume.shape[0]}×{volume.shape[1]}×{volume.shape[2]}
    
    CT Range: [{volume.min():.0f}, {volume.max():.0f}] HU
    
    ──────────────────
    DETECTED ORGANS:
    ──────────────────
    
    🔴 Liver:     {counts.get(1,0):,} voxels
    🟢 Spleen:    {counts.get(2,0):,} voxels  
    🔵 R.Kidney:  {counts.get(3,0):,} voxels
    🟡 L.Kidney:  {counts.get(4,0):,} voxels
    
    Background: {counts.get(0,0):,}
    """
    
    axes[0, 3].text(0.05, 0.5, info_text, transform=axes[0, 3].transAxes,
                    fontsize=10, verticalalignment='center', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='#f0f0f0', edgecolor='#ccc'))
    
    if gt_labels is not None:
        gt_counts = {c: np.sum(gt_labels == c) for c in range(5)}
        gt_text = f"""
    GROUND TRUTH:
    ──────────────────
    
    🔴 Liver:     {gt_counts.get(1,0):,}
    🟢 Spleen:    {gt_counts.get(2,0):,}
    🔵 R.Kidney:  {gt_counts.get(3,0):,}
    🟡 L.Kidney:  {gt_counts.get(4,0):,}
        """
        axes[2, 3].text(0.05, 0.5, gt_text, transform=axes[2, 3].transAxes,
                        fontsize=10, verticalalignment='center', fontfamily='monospace',
                        bbox=dict(boxstyle='round', facecolor='#e8f5e9', edgecolor='#a5d6a7'))
    
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=110, bbox_inches='tight', facecolor='white')
    buf.seek(0)
    plt.close()
    return Image.open(buf)


# ==================== Gradio Handlers ====================

def analyze_demo_image(category):
    images = get_demo_images(category, 1)
    if not images:
        return None, "No images found."
    
    img = np.array(Image.open(images[0]).convert('L'))
    pred, prob, processed = run_2d_inference(img)
    result = create_2d_visualization(processed, pred, prob)
    return result, f"Analyzed: {images[0].name}"


def analyze_random_demo():
    category = random.choice(["HeadCT", "ChestCT", "AbdomenCT"])
    return analyze_demo_image(category)


def analyze_3d_real():
    """Analyze the real 3D CT demo volume."""
    volume, gt_labels = load_3d_demo_volume()
    
    if volume is None:
        return None, "3D demo data not found."
    
    pred = run_3d_inference(volume)
    result = create_3d_visualization(volume, pred, gt_labels)
    return result, f"Analyzed real CT volume: {volume.shape}"


def analyze_3d_synthetic():
    """Generate and analyze synthetic 3D volume."""
    shape = (64, 64, 64)
    volume = np.random.randn(*shape).astype(np.float32) * 0.1
    
    x, y, z = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing='ij')
    
    # Add organs
    for center, radii, val in [((32,32,32), (15,12,10), 0.5), ((45,45,32), (8,6,7), 0.8), ((20,45,32), (6,5,8), 0.6)]:
        mask = ((x-center[0])**2/radii[0]**2 + (y-center[1])**2/radii[1]**2 + (z-center[2])**2/radii[2]**2) < 1
        volume[mask] += val
    
    pred = run_3d_inference(volume)
    result = create_3d_visualization(volume, pred, None)
    return result, "Generated synthetic 64³ volume"


def visualize_brain_tumor(sample_name):
    """Visualize a brain tumor MRI sample with ground truth labels."""
    volume, labels = load_brain_tumor_sample(sample_name)
    
    if volume is None:
        return None, f"Sample {sample_name} not found."
    
    # volume shape is (H, W, D, 4) for 4 MRI modalities: T1, T1ce, T2, FLAIR
    fig, axes = plt.subplots(4, 5, figsize=(18, 14))
    
    modality_names = ['T1', 'T1ce (Contrast)', 'T2', 'FLAIR']
    mid_slice = volume.shape[2] // 2
    
    for mod_idx, mod_name in enumerate(modality_names):
        # Get this modality
        mod_vol = volume[:, :, :, mod_idx]
        
        # Normalize for display
        vmin, vmax = np.percentile(mod_vol[mod_vol > 0], [1, 99]) if mod_vol.max() > 0 else (0, 1)
        
        # Show different slices
        for slice_idx, s in enumerate([mid_slice - 20, mid_slice - 10, mid_slice, mid_slice + 10]):
            s = max(0, min(s, volume.shape[2] - 1))
            axes[mod_idx, slice_idx].imshow(mod_vol[:, :, s].T, cmap='gray', vmin=vmin, vmax=vmax, origin='lower')
            if mod_idx == 0:
                axes[mod_idx, slice_idx].set_title(f'Slice {s}', fontsize=10)
            axes[mod_idx, slice_idx].axis('off')
        
        # Add modality label
        axes[mod_idx, 0].set_ylabel(mod_name, fontsize=11, fontweight='bold')
    
    # Show labels overlay on FLAIR (last column)
    flair = volume[:, :, :, 3]
    vmin, vmax = np.percentile(flair[flair > 0], [1, 99]) if flair.max() > 0 else (0, 1)
    
    for mod_idx in range(4):
        s = mid_slice
        axes[mod_idx, 4].imshow(flair[:, :, s].T, cmap='gray', vmin=vmin, vmax=vmax, origin='lower')
        if labels is not None:
            # Tumor labels: 1=necrotic, 2=edema, 4=enhancing tumor (3 is unused in BraTS)
            label_slice = labels[:, :, s].T
            colors = {1: [1, 0, 0, 0.5], 2: [0, 1, 0, 0.5], 4: [1, 1, 0, 0.5]}
            for lbl, color in colors.items():
                mask = (label_slice == lbl)
                if mask.any():
                    overlay = np.zeros((*label_slice.shape, 4))
                    overlay[mask] = color
                    axes[mod_idx, 4].imshow(overlay, origin='lower')
        axes[mod_idx, 4].axis('off')
    
    axes[0, 4].set_title('FLAIR + Tumor', fontsize=10)
    
    # Legend
    legend_text = "Tumor Regions:\\n🔴 Necrotic core\\n🟢 Peritumoral edema\\n🟡 Enhancing tumor"
    fig.text(0.92, 0.5, legend_text, fontsize=10, va='center', 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.suptitle(f'Brain Tumor MRI: {sample_name}', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 0.9, 0.96])
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight', facecolor='white')
    buf.seek(0)
    plt.close()
    
    return Image.open(buf), f"Loaded {sample_name}: shape {volume.shape}, labels: {np.unique(labels) if labels is not None else 'N/A'}"


def run_brats_inference(sample_name):
    """Run the pre-trained MONAI Model Zoo BraTS model on a sample."""
    if model_brats is None:
        return None, "BraTS model not loaded. Download from MONAI Model Zoo first."
    
    volume, gt_labels = load_brain_tumor_sample(sample_name)
    if volume is None:
        return None, f"Sample {sample_name} not found."
    
    # Prepare input: volume is (H, W, D, 4), need (1, 4, H, W, D)
    # Normalize each channel independently (nonzero normalization)
    vol_norm = np.zeros_like(volume)
    for c in range(4):
        ch = volume[:, :, :, c]
        nonzero_mask = ch > 0
        if nonzero_mask.any():
            mean = ch[nonzero_mask].mean()
            std = ch[nonzero_mask].std()
            vol_norm[:, :, :, c] = np.where(nonzero_mask, (ch - mean) / (std + 1e-8), 0)
    
    # Transpose to (4, H, W, D) and add batch dim
    vol_tensor = torch.from_numpy(vol_norm.transpose(3, 0, 1, 2).astype(np.float32)).unsqueeze(0).to(device)
    
    # Run inference with sliding window
    with torch.no_grad():
        with torch.cuda.amp.autocast():
            pred = brats_inferer(vol_tensor, model_brats)
        pred = torch.sigmoid(pred)
        pred_np = (pred[0].cpu().numpy() > 0.5).astype(np.uint8)  # (3, H, W, D)
    
    # pred_np channels: 0=tumor core, 1=whole tumor, 2=enhancing tumor
    # Create visualization
    fig, axes = plt.subplots(3, 5, figsize=(18, 11))
    
    mid_slice = volume.shape[2] // 2
    slices = [mid_slice - 15, mid_slice, mid_slice + 15]
    
    # Use FLAIR for background
    flair = volume[:, :, :, 3]
    vmin, vmax = np.percentile(flair[flair > 0], [1, 99]) if flair.max() > 0 else (0, 1)
    
    row_labels = ['Ground Truth', 'Model Prediction', 'Comparison']
    
    for col, s in enumerate(slices):
        s = max(0, min(s, volume.shape[2] - 1))
        
        # Row 0: Ground Truth
        axes[0, col].imshow(flair[:, :, s].T, cmap='gray', vmin=vmin, vmax=vmax, origin='lower')
        if gt_labels is not None:
            for lbl, color in {1: [1, 0, 0, 0.5], 2: [0, 1, 0, 0.5], 4: [1, 1, 0, 0.5]}.items():
                mask = (gt_labels[:, :, s] == lbl).T
                if mask.any():
                    overlay = np.zeros((*mask.shape, 4))
                    overlay[mask] = color
                    axes[0, col].imshow(overlay, origin='lower')
        axes[0, col].set_title(f'Slice {s}', fontsize=10)
        axes[0, col].axis('off')
        
        # Row 1: Model Prediction
        axes[1, col].imshow(flair[:, :, s].T, cmap='gray', vmin=vmin, vmax=vmax, origin='lower')
        # pred channels: 0=TC (tumor core), 1=WT (whole tumor), 2=ET (enhancing)
        colors_pred = {0: [1, 0, 0, 0.5], 1: [0, 1, 0, 0.5], 2: [1, 1, 0, 0.5]}
        for ch, color in colors_pred.items():
            mask = pred_np[ch, :, :, s].T > 0
            if mask.any():
                overlay = np.zeros((*mask.shape, 4))
                overlay[mask] = color
                axes[1, col].imshow(overlay, origin='lower')
        axes[1, col].axis('off')
        
        # Row 2: Side-by-side
        axes[2, col].imshow(flair[:, :, s].T, cmap='gray', vmin=vmin, vmax=vmax, origin='lower')
        # Show GT contours in solid, pred contours in dashed
        if gt_labels is not None:
            for lbl in [1, 2, 4]:
                mask = (gt_labels[:, :, s] == lbl).T
                if mask.any():
                    axes[2, col].contour(mask, levels=[0.5], colors=['cyan'], linewidths=1.5)
        # Pred contours
        for ch in range(3):
            mask = pred_np[ch, :, :, s].T > 0
            if mask.any():
                axes[2, col].contour(mask, levels=[0.5], colors=['magenta'], linewidths=1.5, linestyles='dashed')
        axes[2, col].axis('off')
    
    # Add row labels
    for row, label in enumerate(row_labels):
        axes[row, 0].set_ylabel(label, fontsize=11, fontweight='bold')
    
    # Legend column
    for row in range(3):
        axes[row, 3].axis('off')
        axes[row, 4].axis('off')
    
    legend_text = """MONAI Model Zoo
BraTS Segmentation

Ground Truth:
🔴 Necrotic (1)
🟢 Edema (2)  
🟡 Enhancing (4)

Model Output:
🔴 Tumor Core
🟢 Whole Tumor
🟡 Enhancing

Comparison:
━ GT (cyan)
┅ Pred (magenta)"""
    
    axes[1, 3].text(0.1, 0.5, legend_text, fontsize=9, va='center', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.9))
    
    plt.suptitle(f'BraTS Model Inference: {sample_name}', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight', facecolor='white')
    buf.seek(0)
    plt.close()
    
    return Image.open(buf), f"Inference complete on {sample_name} using MONAI Model Zoo BraTS model"


def batch_analyze(category, count):
    count = int(count)
    images = get_demo_images(category, count)
    
    if not images:
        return None, "No images found."
    
    cols = min(4, len(images))
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 5, rows * 2.5))
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx, img_path in enumerate(images):
        row, col = idx // cols, (idx % cols) * 2
        
        img = np.array(Image.open(img_path).convert('L'))
        pred, prob, processed = run_2d_inference(img)
        
        axes[row, col].imshow(processed, cmap='gray')
        axes[row, col].axis('off')
        
        rgb = np.stack([processed]*3, axis=-1)
        overlay = rgb.copy()
        overlay[pred > 0] = [1.0, 0.3, 0.3]
        axes[row, col+1].imshow(0.6*rgb + 0.4*overlay)
        axes[row, col+1].set_title("⚠️" if pred.max() > 0 else "✓", fontsize=14)
        axes[row, col+1].axis('off')
    
    for idx in range(len(images), rows * cols):
        row, col = idx // cols, (idx % cols) * 2
        axes[row, col].axis('off')
        axes[row, col+1].axis('off')
    
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='white')
    buf.seek(0)
    plt.close()
    return Image.open(buf), f"Analyzed {len(images)} images"


# ==================== Interface ====================

def build_interface():
    with gr.Blocks(title="MONAI Segmentation", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🏥 MONAI Medical Image Segmentation
        Real-time deep learning analysis using MONAI framework
        """)
        
        with gr.Tabs():
            with gr.TabItem("🧠 2D Analysis"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("**Demo Images (MedNIST)**")
                        category = gr.Dropdown(list(DEMO_CATEGORIES.keys()), value="HeadCT", label="Category")
                        with gr.Row():
                            demo_btn = gr.Button("🎲 Random Image", variant="primary")
                            any_btn = gr.Button("🎯 Any Category")
                        
                        gr.Markdown("**Batch Analysis**")
                        batch_n = gr.Slider(2, 8, value=4, step=1, label="Count")
                        batch_btn = gr.Button("📊 Batch Analyze")
                    
                    with gr.Column(scale=2):
                        out_2d = gr.Image(label="Results", type="pil")
                        status_2d = gr.Textbox(label="Status")
                
                demo_btn.click(analyze_demo_image, [category], [out_2d, status_2d])
                any_btn.click(analyze_random_demo, [], [out_2d, status_2d])
                batch_btn.click(batch_analyze, [category, batch_n], [out_2d, status_2d])
            
            with gr.TabItem("🫁 3D Segmentation"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("""
                        **3D CT Volume Analysis**
                        
                        Segments organs in 3D CT data:
                        - 🔴 Liver
                        - 🟢 Spleen  
                        - 🔵 Right Kidney
                        - 🟡 Left Kidney
                        """)
                        real_btn = gr.Button("🏥 Analyze Real CT Volume", variant="primary", size="lg")
                        synth_btn = gr.Button("🧪 Generate Synthetic", variant="secondary")
                    
                    with gr.Column(scale=2):
                        out_3d = gr.Image(label="3D Results", type="pil")
                        status_3d = gr.Textbox(label="Status")
                
                real_btn.click(analyze_3d_real, [], [out_3d, status_3d])
                synth_btn.click(analyze_3d_synthetic, [], [out_3d, status_3d])
            
            with gr.TabItem("🧠 Brain Tumor MRI"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("""
                        **BraTS Dataset Samples**
                        
                        Real brain tumor MRI from Medical Segmentation Decathlon.
                        
                        **4 MRI Modalities:**
                        - T1-weighted
                        - T1ce (contrast enhanced)
                        - T2-weighted
                        - FLAIR
                        
                        **Tumor Labels:**
                        - 🔴 Necrotic core
                        - 🟢 Peritumoral edema
                        - 🟡 Enhancing tumor
                        """)
                        tumor_samples = get_brain_tumor_samples()
                        sample_dropdown = gr.Dropdown(
                            choices=tumor_samples if tumor_samples else ["No samples found"],
                            value=tumor_samples[0] if tumor_samples else None,
                            label="Select Sample"
                        )
                        tumor_btn = gr.Button("👁️ View MRI Data", variant="secondary", size="lg")
                        gr.Markdown("---")
                        gr.Markdown("**🤖 MONAI Model Zoo**")
                        infer_btn = gr.Button("🧠 Run BraTS Model", variant="primary", size="lg")
                        gr.Markdown("*Pre-trained SegResNet from MONAI*")
                    
                    with gr.Column(scale=2):
                        out_tumor = gr.Image(label="Brain Tumor MRI", type="pil")
                        status_tumor = gr.Textbox(label="Status")
                
                tumor_btn.click(visualize_brain_tumor, [sample_dropdown], [out_tumor, status_tumor])
                infer_btn.click(run_brats_inference, [sample_dropdown], [out_tumor, status_tumor])
            
            with gr.TabItem("ℹ️ About"):
                gr.Markdown("""
                ## Demo Data
                
                **2D Images:** MedNIST dataset (58,954 images)
                - HeadCT, ChestCT, AbdomenCT, BreastMRI, CXR, Hand
                
                **3D Volume:** Synthetic abdominal CT (128×128×64)
                - Realistic HU values and organ structures
                - Ground truth labels for comparison
                
                **Brain Tumor MRI:** BraTS 2018 samples (2 volumes)
                - 4 MRI modalities (T1, T1ce, T2, FLAIR)
                - Ground truth tumor segmentation
                
                ## Models
                
                | Model | Source | Task |
                |-------|--------|------|
                | 2D UNet | Trained locally | Tumor detection |
                | 3D UNet | Trained locally | Organ segmentation |
                | **SegResNet** | **MONAI Model Zoo** | Brain tumor segmentation |
                
                The BraTS model is a pre-trained SegResNet from the [MONAI Model Zoo](https://monai.io/model-zoo.html),
                trained on the BraTS 2018 challenge dataset for multimodal brain tumor segmentation.
                
                Built with **MONAI**, **PyTorch**, and **Gradio**
                """)
    
    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    
    print("\n" + "="*50)
    print("MONAI Segmentation Web Interface")
    print("="*50)
    
    load_models()
    
    if DEMO_DATA.exists():
        total = sum(len(list((DEMO_DATA/c).glob("*"))) for c in DEMO_CATEGORIES if (DEMO_DATA/c).exists())
        print(f"✓ 2D demo data: {total:,} images")
    
    if DEMO_3D.exists():
        files = list(DEMO_3D.glob("*.nii.gz"))
        print(f"✓ 3D demo data: {len(files)} volumes")
    
    demo = build_interface()
    print(f"\n🚀 Server: http://0.0.0.0:{args.port}")
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
