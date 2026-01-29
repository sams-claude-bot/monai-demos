# MONAI Segmentation Demos

Two complete demos showing medical image segmentation with MONAI and PyTorch.

## Setup

```bash
# Install dependencies (already done if you're reading this)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install monai nibabel matplotlib scikit-image pillow tqdm
```

## Demo 1: 3D Organ Segmentation

Multi-organ segmentation using a 3D UNet on synthetic volumetric data.

**Features:**
- 3D UNet architecture with residual units
- Dice + Cross-Entropy loss
- Sliding window inference for full volumes
- 3 synthetic organ classes

**Run:**
```bash
python demo_3d_organ_segmentation.py --epochs 20
```

**Output:**
- `monai_3d_demo/3d_organ_unet.pth` - Trained model
- `monai_3d_demo/3d_segmentation_results.png` - Visualization
- `monai_3d_demo/training_curves.png` - Loss/metric plots

---

## Demo 2: 2D Tumor Segmentation

Binary tumor segmentation on synthetic brain MRI-like images.

**Features:**
- 2D UNet with dropout
- Realistic synthetic brain MRI with tumors
- Data augmentation (rotation, flipping, intensity)
- Probability maps and overlay visualizations
- TP/FP/FN analysis

**Run:**
```bash
python demo_2d_tumor_segmentation.py --epochs 50 --samples 200
```

**Output:**
- `monai_2d_demo/2d_tumor_unet.pth` - Trained model
- `monai_2d_demo/2d_tumor_results.png` - Grid of predictions
- `monai_2d_demo/2d_tumor_overlay.png` - Detailed overlay analysis
- `monai_2d_demo/training_curves.png` - Training history

---

## Hardware

Tested on:
- NVIDIA RTX 3090 (24GB)
- CUDA 12.2
- Python 3.8

Both demos will run on CPU but significantly slower.

---

## Key MONAI Concepts Demonstrated

| Concept | 3D Demo | 2D Demo |
|---------|---------|---------|
| Transforms | ✓ | ✓ |
| UNet | ✓ | ✓ |
| DiceCELoss | ✓ | ✓ |
| DiceMetric | ✓ | ✓ |
| Sliding Window Inference | ✓ | |
| Data Augmentation | ✓ | ✓ |
| GPU Acceleration | ✓ | ✓ |

## Next Steps

1. **Use real data**: Medical Segmentation Decathlon (http://medicaldecathlon.com)
2. **Try Auto3DSeg**: Automated pipeline for best results
3. **Deploy with MONAI Deploy**: Package models for clinical use
