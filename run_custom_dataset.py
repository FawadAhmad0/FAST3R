#!/usr/bin/env python3
"""
Fast3R Custom Dataset Inference Script
=======================================
This script runs Fast3R on your custom image datasets for multi-view 3D reconstruction.
Optimized for GPUs with 12GB VRAM (like NVIDIA Titan XP).

Usage:
    python run_custom_dataset.py --images_dir /path/to/your/images --output_dir ./output

Or with specific images:
    python run_custom_dataset.py --images image1.jpg image2.jpg image3.jpg --output_dir ./output
"""

import os
import sys
import argparse
import torch
import numpy as np
from pathlib import Path


def patch_attention_for_older_gpus(model):
    """
    Patch the attention modules in the model to use 'pytorch_naive' implementation
    instead of 'flash_attention'. This is required for GPUs older than Ampere (sm80),
    such as Pascal (sm61) GPUs like Titan XP.
    
    FlashAttention only supports sm80+ GPUs, so we fallback to naive PyTorch attention.
    """
    patched_count = 0
    
    def patch_module(module):
        nonlocal patched_count
        if hasattr(module, 'attn_implementation'):
            if module.attn_implementation in ('flash_attention', 'pytorch_auto'):
                module.attn_implementation = 'pytorch_naive'
                patched_count += 1
        
        for child in module.children():
            patch_module(child)
    
    patch_module(model)
    return patched_count


def check_gpu_supports_flash_attention():
    """Check if GPU supports FlashAttention (requires sm80+)."""
    if not torch.cuda.is_available():
        return False
    
    # Get compute capability
    major, minor = torch.cuda.get_device_capability(0)
    sm_version = major * 10 + minor
    
    # FlashAttention requires sm80 (Ampere) or higher
    return sm_version >= 80

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Fast3R 3D reconstruction on custom datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Process all images in a directory
    python run_custom_dataset.py --images_dir ./my_images --output_dir ./output
    
    # Process specific images
    python run_custom_dataset.py --images img1.jpg img2.jpg img3.jpg --output_dir ./output
    
    # With lower resolution for memory-constrained GPUs
    python run_custom_dataset.py --images_dir ./my_images --image_size 224 --output_dir ./output
    
    # Save point cloud to file
    python run_custom_dataset.py --images_dir ./my_images --output_dir ./output --save_ply
        """
    )
    
    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--images_dir",
        type=str,
        help="Directory containing input images"
    )
    input_group.add_argument(
        "--images",
        nargs="+",
        type=str,
        help="List of input image paths"
    )
    
    # Output options
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./fast3r_output",
        help="Directory to save outputs (default: ./fast3r_output)"
    )
    
    # Model options
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="jedyang97/Fast3R_ViT_Large_512",
        help="HuggingFace model checkpoint or local path (default: jedyang97/Fast3R_ViT_Large_512)"
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=512,
        choices=[224, 512],
        help="Image resolution for inference (224 or 512). Use 224 for memory-constrained GPUs."
    )
    
    # GPU/Performance options
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to run inference on (default: cuda)"
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["float32", "float16", "bfloat16"],
        help="Data type for inference. Use float16/bfloat16 to reduce memory."
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=None,
        help="Maximum number of images to process (for memory management)"
    )
    
    # Output options
    parser.add_argument(
        "--save_ply",
        action="store_true",
        help="Save point cloud as PLY file"
    )
    parser.add_argument(
        "--save_poses",
        action="store_true",
        help="Save estimated camera poses to JSON"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Launch 3D visualization (requires display)"
    )
    parser.add_argument(
        "--conf_threshold",
        type=float,
        default=1.5,
        help="Confidence threshold percentile for filtering points (default: 1.5)"
    )
    
    return parser.parse_args()


def get_image_files(images_dir=None, images=None, max_images=None):
    """Get list of image files from directory or explicit list."""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.heic', '.heif'}
    
    if images_dir:
        images_dir = Path(images_dir)
        if not images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {images_dir}")
        
        files = []
        for ext in image_extensions:
            files.extend(images_dir.glob(f"*{ext}"))
            files.extend(images_dir.glob(f"*{ext.upper()}"))
        
        files = sorted([str(f) for f in files])
    else:
        files = images
        # Validate files exist
        for f in files:
            if not os.path.exists(f):
                raise FileNotFoundError(f"Image not found: {f}")
    
    if not files:
        raise ValueError("No valid image files found!")
    
    if max_images and len(files) > max_images:
        print(f"⚠️ Limiting to {max_images} images (from {len(files)})")
        files = files[:max_images]
    
    return files


def estimate_memory_usage(num_images, image_size):
    """Estimate GPU memory usage based on number of images."""
    # Rough estimates based on empirical testing
    base_memory_gb = 3.0  # Model weights
    per_image_512 = 0.15  # GB per image at 512 resolution
    per_image_224 = 0.05  # GB per image at 224 resolution
    
    per_image = per_image_512 if image_size == 512 else per_image_224
    estimated_gb = base_memory_gb + (num_images * per_image)
    
    return estimated_gb


def save_point_cloud_ply(points, colors, output_path):
    """Save point cloud as PLY file."""
    try:
        import open3d as o3d
        
        # Flatten points and colors
        pts = points.reshape(-1, 3)
        cols = colors.reshape(-1, 3)
        
        # Filter out invalid points (NaN or Inf)
        valid_mask = np.isfinite(pts).all(axis=1)
        pts = pts[valid_mask]
        cols = cols[valid_mask]
        
        # Create Open3D point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd.colors = o3d.utility.Vector3dVector(cols / 255.0 if cols.max() > 1 else cols)
        
        # Save
        o3d.io.write_point_cloud(str(output_path), pcd)
        print(f"✅ Point cloud saved to: {output_path}")
        return True
    except Exception as e:
        print(f"❌ Failed to save PLY: {e}")
        return False


def save_camera_poses(poses, focals, output_path):
    """Save camera poses to JSON file."""
    import json
    
    poses_data = {
        "camera_poses": [],
        "focal_lengths": focals.tolist() if isinstance(focals, np.ndarray) else focals
    }
    
    for i, pose in enumerate(poses):
        poses_data["camera_poses"].append({
            "view_index": i,
            "c2w_matrix": pose.tolist() if isinstance(pose, np.ndarray) else pose
        })
    
    with open(output_path, 'w') as f:
        json.dump(poses_data, f, indent=2)
    
    print(f"✅ Camera poses saved to: {output_path}")


def save_trajectory_txt(poses, output_path):
    """
    Save camera trajectory as TXT file in TUM format.
    Format: timestamp tx ty tz qx qy qz qw
    
    Also saves a simple XYZ trajectory file.
    """
    from scipy.spatial.transform import Rotation
    
    # Save TUM format (timestamp tx ty tz qx qy qz qw)
    tum_path = str(output_path).replace('.txt', '_tum.txt')
    xyz_path = str(output_path)
    
    with open(tum_path, 'w') as f_tum, open(xyz_path, 'w') as f_xyz:
        f_tum.write("# TUM format: timestamp tx ty tz qx qy qz qw\n")
        f_xyz.write("# Camera trajectory: frame tx ty tz\n")
        
        for i, pose in enumerate(poses):
            pose = np.array(pose) if not isinstance(pose, np.ndarray) else pose
            
            # Extract translation (camera position)
            tx, ty, tz = pose[:3, 3]
            
            # Extract rotation and convert to quaternion
            rotation_matrix = pose[:3, :3]
            rot = Rotation.from_matrix(rotation_matrix)
            quat = rot.as_quat()  # Returns [qx, qy, qz, qw]
            qx, qy, qz, qw = quat
            
            # Write TUM format
            f_tum.write(f"{i} {tx:.6f} {ty:.6f} {tz:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n")
            
            # Write simple XYZ format
            f_xyz.write(f"{i} {tx:.6f} {ty:.6f} {tz:.6f}\n")
    
    print(f"✅ Trajectory saved to: {xyz_path}")
    print(f"✅ TUM format trajectory saved to: {tum_path}")


def main():
    args = parse_args()
    
    print("="*60)
    print("⚡ Fast3R Custom Dataset Inference ⚡")
    print("="*60)
    
    # Setup device
    if args.device == "cuda" and not torch.cuda.is_available():
        print("⚠️ CUDA not available, falling back to CPU")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"🖥️ GPU: {gpu_name} ({gpu_memory:.1f} GB)")
    
    # Get image files
    print("\n📁 Loading images...")
    image_files = get_image_files(args.images_dir, args.images, args.max_images)
    print(f"   Found {len(image_files)} images")
    
    # Estimate memory
    estimated_memory = estimate_memory_usage(len(image_files), args.image_size)
    print(f"   Estimated GPU memory: ~{estimated_memory:.1f} GB")
    
    if device.type == "cuda" and estimated_memory > gpu_memory * 0.9:
        print(f"⚠️ WARNING: Estimated memory ({estimated_memory:.1f} GB) may exceed GPU capacity!")
        print("   Consider using --image_size 224 or --max_images to reduce memory usage")
    
    # Import Fast3R modules
    print("\n🔧 Loading Fast3R model...")
    from fast3r.dust3r.utils.image import load_images
    from fast3r.dust3r.inference_multiview import inference
    from fast3r.models.fast3r import Fast3R
    from fast3r.models.multiview_dust3r_module import MultiViewDUSt3RLitModule
    
    # Load model
    model = Fast3R.from_pretrained(args.checkpoint)
    
    # Check GPU compatibility and patch attention if needed
    if device.type == "cuda" and not check_gpu_supports_flash_attention():
        major, minor = torch.cuda.get_device_capability(0)
        print(f"   ⚠️ GPU (sm{major}{minor}) doesn't support FlashAttention, patching to use PyTorch naive attention...")
        patched = patch_attention_for_older_gpus(model)
        print(f"   ✅ Patched {patched} attention modules")
    
    model = model.to(device)
    model.eval()
    
    # Create lightning module wrapper
    lit_module = MultiViewDUSt3RLitModule.load_for_inference(model)
    lit_module.eval()
    
    print(f"   Model loaded: {args.checkpoint}")
    
    # Load images
    print(f"\n📷 Processing {len(image_files)} images at {args.image_size}px resolution...")
    images = load_images(image_files, size=args.image_size, verbose=True)
    
    # Setup dtype
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16
    }
    dtype = dtype_map[args.dtype]
    
    # Run inference
    print("\n🚀 Running Fast3R inference...")
    with torch.no_grad():
        output_dict, profiling_info = inference(
            images,
            model,
            device,
            dtype=dtype,
            verbose=True,
            profiling=True,
        )
    
    print(f"   ✅ Inference completed in {profiling_info['total_time']:.2f} seconds")
    
    # Estimate camera poses
    print("\n📐 Estimating camera poses...")
    poses_c2w_batch, estimated_focals = MultiViewDUSt3RLitModule.estimate_camera_poses(
        output_dict['preds'],
        niter_PnP=100,
        focal_length_estimation_method='first_view_from_global_head'
    )
    camera_poses = poses_c2w_batch[0]
    
    print(f"   ✅ Estimated {len(camera_poses)} camera poses")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Collect point clouds and colors
    all_points = []
    all_colors = []
    
    for view_idx, (pred, view) in enumerate(zip(output_dict['preds'], output_dict['views'])):
        pts = pred['pts3d_in_other_view'].cpu().numpy()
        
        # Get colors from original image
        img = view['img'].cpu().numpy()[0]  # Shape: (3, H, W)
        img = np.transpose(img, (1, 2, 0))  # Shape: (H, W, 3)
        img = ((img + 1) / 2 * 255).clip(0, 255).astype(np.uint8)  # Denormalize
        
        # Resize colors to match point cloud shape
        pts_shape = pts.shape[1:3]  # (H, W)
        if img.shape[:2] != pts_shape:
            from PIL import Image
            img = np.array(Image.fromarray(img).resize((pts_shape[1], pts_shape[0])))
        
        all_points.append(pts[0])  # Remove batch dimension
        all_colors.append(img)
    
    all_points = np.concatenate([p.reshape(-1, 3) for p in all_points], axis=0)
    all_colors = np.concatenate([c.reshape(-1, 3) for c in all_colors], axis=0)
    
    print(f"\n📊 Results:")
    print(f"   Total 3D points: {len(all_points):,}")
    print(f"   Camera views: {len(camera_poses)}")
    
    # Save outputs
    if args.save_ply:
        ply_path = output_dir / "point_cloud.ply"
        save_point_cloud_ply(all_points, all_colors, ply_path)
    
    if args.save_poses:
        poses_path = output_dir / "camera_poses.json"
        save_camera_poses(camera_poses, estimated_focals, poses_path)
    
    # Always save trajectory TXT file
    trajectory_path = output_dir / "trajectory.txt"
    save_trajectory_txt(camera_poses, trajectory_path)
    
    # Save summary
    import json
    summary = {
        "num_images": len(image_files),
        "image_resolution": args.image_size,
        "num_points": int(len(all_points)),
        "inference_time_sec": profiling_info['total_time'],
        "model_checkpoint": args.checkpoint,
        "image_files": image_files
    }
    
    summary_path = output_dir / "reconstruction_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"   Summary saved to: {summary_path}")
    
    # Save numpy arrays
    np.save(output_dir / "points.npy", all_points)
    np.save(output_dir / "colors.npy", all_colors)
    print(f"   Point data saved to: {output_dir}/points.npy and colors.npy")
    
    # Visualization
    if args.visualize:
        print("\n🎨 Launching visualization...")
        try:
            from fast3r.viz.viser_visualizer import start_visualization
            from fast3r.models.multiview_dust3r_module import MultiViewDUSt3RLitModule
            
            # Align points
            lit_module.align_local_pts3d_to_global(
                preds=output_dict['preds'],
                views=output_dict['views'],
                min_conf_thr_percentile=85
            )
            
            server = start_visualization(
                output=output_dict,
                min_conf_thr_percentile=10,
                global_conf_thr_value_to_drop_view=args.conf_threshold,
            )
            
            print("   🌐 Visualization server started!")
            print("   Press Ctrl+C to stop the server")
            
            # Keep server running
            import time
            while True:
                time.sleep(1)
                
        except KeyboardInterrupt:
            print("\n   Visualization stopped.")
        except Exception as e:
            print(f"   ❌ Visualization failed: {e}")
            print("   You can still view the saved PLY file in any 3D viewer.")
    
    # Cleanup
    if device.type == "cuda":
        torch.cuda.empty_cache()
    
    print("\n" + "="*60)
    print("✅ Fast3R reconstruction complete!")
    print(f"   Output saved to: {output_dir}")
    print("="*60)


if __name__ == "__main__":
    main()