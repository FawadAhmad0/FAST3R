# Fast3R Custom Dataset Guide

## Quick Start for NVIDIA Titan XP (12GB)

### 1. Setup Environment

```bash
# Make the setup script executable and run it
chmod +x setup_fast3r.sh
./setup_fast3r.sh
```

Or manually:
```bash
# Create conda environment
conda create -n fast3r python=3.11 cmake=3.14.0 -y
conda activate fast3r

# Install PyTorch (adjust CUDA version if needed)
conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia

# Install requirements
pip install -r requirements.txt
pip install -e .
```

### 2. Run on Your Custom Images

**Basic usage:**
```bash
# Activate environment
conda activate fast3r

# Process images from a directory
python run_custom_dataset.py --images_dir /path/to/your/images --output_dir ./output --save_ply

# Process specific images
python run_custom_dataset.py --images img1.jpg img2.jpg img3.jpg --output_dir ./output --save_ply
```

**Memory-optimized for Titan XP:**
```bash
# Use 224px resolution for more images
python run_custom_dataset.py --images_dir ./images --image_size 224 --output_dir ./output --save_ply

# Limit number of images
python run_custom_dataset.py --images_dir ./images --max_images 15 --output_dir ./output --save_ply

# Use half precision
python run_custom_dataset.py --images_dir ./images --dtype float16 --output_dir ./output --save_ply
```

**With visualization:**
```bash
python run_custom_dataset.py --images_dir ./images --output_dir ./output --save_ply --visualize
```

### 3. Interactive Demo

```bash
python fast3r/viz/demo.py
```
This opens a Gradio web interface for uploading images/videos.

---

## GPU Memory Guidelines for Titan XP (12GB)

| Resolution | Max Images (approx) | Memory Usage |
|------------|---------------------|--------------|
| 512×512    | ~50-60              | ~10-11 GB    |
| 512×512    | ~30                 | ~7-8 GB      |
| 512×512    | ~15                 | ~5-6 GB      |
| 224×224    | ~100-150            | ~10-11 GB    |
| 224×224    | ~50                 | ~5-6 GB      |

**Tips:**
- Start with `--image_size 224` if you have many images
- Use `--max_images 20` if you encounter OOM errors
- Use `--dtype float16` for ~30% memory reduction
- The model downloads automatically from HuggingFace on first run

---

## Output Files

After running, you'll find in your output directory:

| File | Description |
|------|-------------|
| `point_cloud.ply` | 3D point cloud (if `--save_ply`) |
| `camera_poses.json` | Estimated camera poses (if `--save_poses`) |
| `points.npy` | Raw 3D point data (NumPy) |
| `colors.npy` | Point colors (NumPy) |
| `reconstruction_summary.json` | Processing metadata |

---

## Viewing Results

**Point Cloud Viewers:**
- [MeshLab](https://www.meshlab.net/) - Free, cross-platform
- [CloudCompare](https://www.cloudcompare.org/) - Free, feature-rich
- Open3D (Python): `python -c "import open3d as o3d; o3d.visualization.draw_geometries([o3d.io.read_point_cloud('output/point_cloud.ply')])"`

---

## Troubleshooting

**CUDA Out of Memory:**
```bash
# Lower resolution
python run_custom_dataset.py --images_dir ./images --image_size 224 --output_dir ./output

# Fewer images
python run_custom_dataset.py --images_dir ./images --max_images 15 --output_dir ./output
```

**FlashAttention not available:**
Fast3R should fall back to PyTorch attention automatically. If issues persist, check [Issue #17](https://github.com/facebookresearch/fast3r/issues/17).

**Model download issues:**
Pre-download from HuggingFace:
```bash
pip install huggingface-hub
huggingface-cli download jedyang97/Fast3R_ViT_Large_512 --local-dir ./checkpoints/Fast3R_ViT_Large_512
```
Then use: `--checkpoint ./checkpoints/Fast3R_ViT_Large_512`

---

## Custom Dataset Tips

1. **Image Quality**: Higher resolution source images = better reconstruction
2. **Overlap**: Ensure ~50-70% overlap between adjacent views
3. **Coverage**: Capture objects/scenes from multiple angles
4. **Lighting**: Consistent lighting across images works best
5. **File Formats**: Supports JPG, PNG, BMP, WebP, HEIC
