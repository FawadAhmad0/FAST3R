#!/usr/bin/env python3
"""
Fast3R Batch Processing Script for Large Datasets
==================================================
Processes large image sequences in overlapping batches to handle GPU memory limits.
Results are merged into a single trajectory file.


"""

import os
import sys
import argparse
import torch
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation


def parse_args():
    parser = argparse.ArgumentParser(
        description="Process large image sequences in batches for Fast3R 3D reconstruction"
    )
    
    parser.add_argument("--images_dir", type=str, required=True,
                        help="Directory containing input images")
    parser.add_argument("--output_dir", type=str, default="./output_batch",
                        help="Directory to save outputs")
    parser.add_argument("--batch_size", type=int, default=60,
                        help="Number of images per batch (default: 60 for 12GB GPU)")
    parser.add_argument("--overlap", type=int, default=10,
                        help="Overlap between batches for alignment (default: 10)")
    parser.add_argument("--image_size", type=int, default=224, choices=[224, 512],
                        help="Image resolution (default: 224 for memory efficiency)")
    parser.add_argument("--checkpoint", type=str, 
                        default="jedyang97/Fast3R_ViT_Large_512",
                        help="Model checkpoint")
    parser.add_argument("--save_ply", action="store_true",
                        help="Save combined point cloud as PLY")
    
    return parser.parse_args()


def patch_attention_for_older_gpus(model):
    """Patch attention modules for GPUs that don't support FlashAttention."""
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
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return (major * 10 + minor) >= 80


def get_image_files(images_dir):
    """Get sorted list of image files."""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    # Expand ~ to home directory
    images_dir = Path(os.path.expanduser(images_dir))
    
    if not images_dir.exists():
        raise FileNotFoundError(f"Directory not found: {images_dir}")
    
    files = []
    for ext in image_extensions:
        files.extend(images_dir.glob(f"*{ext}"))
        files.extend(images_dir.glob(f"*{ext.upper()}"))
    
    return sorted([str(f) for f in files])


def transform_poses(poses, transform_matrix):
    """Apply a transformation to a list of poses."""
    transformed = []
    for pose in poses:
        transformed.append(transform_matrix @ pose)
    return transformed


def align_trajectories(poses1, poses2, overlap_indices1, overlap_indices2):
    """
    Align poses2 to poses1 using overlapping frames.
    Returns the transformation matrix and aligned poses2.
    """
    # Use the last frame of poses1 and first frame of poses2 from overlap
    T1 = poses1[overlap_indices1[-1]]  # Last overlapping pose from batch 1
    T2 = poses2[overlap_indices2[0]]   # First overlapping pose from batch 2
    
    # Compute transformation: T_align = T1 @ inv(T2)
    T2_inv = np.linalg.inv(T2)
    T_align = T1 @ T2_inv
    
    # Transform all poses in poses2
    aligned_poses2 = []
    for pose in poses2:
        aligned_poses2.append(T_align @ pose)
    
    return aligned_poses2, T_align


def save_trajectory_txt(poses, output_path, image_files=None):
    """Save trajectory in TUM format."""
    tum_path = str(output_path).replace('.txt', '_tum.txt')
    xyz_path = str(output_path)
    
    with open(tum_path, 'w') as f_tum, open(xyz_path, 'w') as f_xyz:
        f_tum.write("# TUM format: frame tx ty tz qx qy qz qw\n")
        f_xyz.write("# Camera trajectory: frame tx ty tz\n")
        
        for i, pose in enumerate(poses):
            pose = np.array(pose) if not isinstance(pose, np.ndarray) else pose
            tx, ty, tz = pose[:3, 3]
            rot = Rotation.from_matrix(pose[:3, :3])
            qx, qy, qz, qw = rot.as_quat()
            
            f_tum.write(f"{i} {tx:.6f} {ty:.6f} {tz:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n")
            f_xyz.write(f"{i} {tx:.6f} {ty:.6f} {tz:.6f}\n")
    
    print(f"✅ Trajectory saved: {xyz_path}")
    print(f"✅ TUM trajectory saved: {tum_path}")


def save_point_cloud_ply(points, colors, output_path):
    """Save point cloud as PLY file."""
    try:
        import open3d as o3d
        
        pts = points.reshape(-1, 3)
        cols = colors.reshape(-1, 3)
        
        # Filter out invalid points
        valid_mask = np.isfinite(pts).all(axis=1)
        pts = pts[valid_mask]
        cols = cols[valid_mask]
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd.colors = o3d.utility.Vector3dVector(cols / 255.0 if cols.max() > 1 else cols)
        
        o3d.io.write_point_cloud(str(output_path), pcd)
        print(f"✅ Point cloud saved: {output_path}")
        return True
    except Exception as e:
        print(f"❌ Failed to save PLY: {e}")
        return False


def save_camera_poses_json(poses, focals, output_path):
    """Save camera poses to JSON file."""
    import json
    
    poses_data = {
        "camera_poses": [],
        "focal_lengths": focals if isinstance(focals, list) else [float(focals)] * len(poses)
    }
    
    for i, pose in enumerate(poses):
        pose = np.array(pose) if not isinstance(pose, np.ndarray) else pose
        poses_data["camera_poses"].append({
            "view_index": i,
            "c2w_matrix": pose.tolist()
        })
    
    with open(output_path, 'w') as f:
        json.dump(poses_data, f, indent=2)
    
    print(f"✅ Camera poses saved: {output_path}")


def main():
    args = parse_args()
    
    print("="*60)
    print("⚡ Fast3R Batch Processing for Large Datasets ⚡")
    print("="*60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"🖥️ GPU: {gpu_name} ({gpu_memory:.1f} GB)")
    
    # Get all image files
    image_files = get_image_files(args.images_dir)
    print(f"\n📁 Found {len(image_files)} images")
    print(f"   Batch size: {args.batch_size}, Overlap: {args.overlap}")
    
    if len(image_files) == 0:
        print("❌ No images found! Check the directory path.")
        print(f"   Searched in: {os.path.expanduser(args.images_dir)}")
        return
    
    # Calculate number of batches
    effective_batch = args.batch_size - args.overlap
    num_batches = (len(image_files) - args.overlap) // effective_batch + 1
    print(f"   Will process in {num_batches} batches")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Import Fast3R modules
    print("\n🔧 Loading Fast3R model...")
    from fast3r.dust3r.utils.image import load_images
    from fast3r.dust3r.inference_multiview import inference
    from fast3r.models.fast3r import Fast3R
    from fast3r.models.multiview_dust3r_module import MultiViewDUSt3RLitModule
    
    model = Fast3R.from_pretrained(args.checkpoint)
    
    if device.type == "cuda" and not check_gpu_supports_flash_attention():
        major, minor = torch.cuda.get_device_capability(0)
        print(f"   ⚠️ GPU (sm{major}{minor}) patching for older GPU...")
        patched = patch_attention_for_older_gpus(model)
        print(f"   ✅ Patched {patched} attention modules")
    
    model = model.to(device)
    model.eval()
    
    lit_module = MultiViewDUSt3RLitModule.load_for_inference(model)
    lit_module.eval()
    
    # Process batches
    all_poses = []
    all_points = []
    all_colors = []
    batch_results = []
    
    for batch_idx in range(num_batches):
        start_idx = batch_idx * effective_batch
        end_idx = min(start_idx + args.batch_size, len(image_files))
        
        batch_files = image_files[start_idx:end_idx]
        
        print(f"\n{'='*40}")
        print(f"📦 Batch {batch_idx + 1}/{num_batches}: images {start_idx} to {end_idx-1}")
        print(f"{'='*40}")
        
        # Load batch images
        images = load_images(batch_files, size=args.image_size, verbose=False)
        print(f"   Loaded {len(images)} images")
        
        # Run inference
        print("   Running inference...")
        with torch.no_grad():
            output_dict, profiling_info = inference(
                images, model, device,
                dtype=torch.float32,
                verbose=False,
                profiling=True,
            )
        
        print(f"   ✅ Inference: {profiling_info['total_time']:.2f}s")
        
        # Estimate camera poses
        poses_c2w_batch, estimated_focals = MultiViewDUSt3RLitModule.estimate_camera_poses(
            output_dict['preds'],
            niter_PnP=100,
            focal_length_estimation_method='first_view_from_global_head'
        )
        batch_poses = [np.array(p) for p in poses_c2w_batch[0]]
        
        # Collect point cloud data for this batch
        batch_points = []
        batch_colors = []
        for view_idx, (pred, view) in enumerate(zip(output_dict['preds'], output_dict['views'])):
            pts = pred['pts3d_in_other_view'].cpu().numpy()
            
            # Get colors from image
            img = view['img'].cpu().numpy()[0]  # (3, H, W)
            img = np.transpose(img, (1, 2, 0))  # (H, W, 3)
            img = ((img + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
            
            # Resize colors to match points shape
            pts_shape = pts.shape[1:3]
            if img.shape[:2] != pts_shape:
                from PIL import Image
                img = np.array(Image.fromarray(img).resize((pts_shape[1], pts_shape[0])))
            
            batch_points.append(pts[0].reshape(-1, 3))
            batch_colors.append(img.reshape(-1, 3))
        
        # Store batch results
        batch_results.append({
            'start_idx': start_idx,
            'end_idx': end_idx,
            'poses': batch_poses,
            'focals': estimated_focals,
            'points': batch_points,
            'colors': batch_colors
        })
        
        # Clear GPU memory
        del output_dict
        torch.cuda.empty_cache()
        
        print(f"   ✅ Estimated {len(batch_poses)} poses, collected {sum(len(p) for p in batch_points):,} points")
    
    # Merge trajectories
    print(f"\n{'='*40}")
    print("🔗 Merging trajectories...")
    print(f"{'='*40}")
    
    # Start with first batch
    merged_poses = list(batch_results[0]['poses'])
    all_points = batch_results[0]['points'].copy()
    all_colors = batch_results[0]['colors'].copy()
    
    for i in range(1, len(batch_results)):
        prev_batch = batch_results[i-1]
        curr_batch = batch_results[i]
        
        # Find overlap indices
        overlap_start = curr_batch['start_idx']
        overlap_end = prev_batch['end_idx']
        
        # Indices within each batch
        prev_overlap_indices = list(range(overlap_start - prev_batch['start_idx'], 
                                          overlap_end - prev_batch['start_idx']))
        curr_overlap_indices = list(range(0, overlap_end - overlap_start))
        
        # Align current batch to previous
        aligned_poses, _ = align_trajectories(
            prev_batch['poses'], 
            curr_batch['poses'],
            prev_overlap_indices,
            curr_overlap_indices
        )
        
        # Append non-overlapping poses and points
        non_overlap_start = len(curr_overlap_indices)
        merged_poses.extend(aligned_poses[non_overlap_start:])
        all_points.extend(curr_batch['points'][non_overlap_start:])
        all_colors.extend(curr_batch['colors'][non_overlap_start:])
        
        print(f"   Merged batch {i+1}: {len(merged_poses)} total poses")
    
    # Combine all points and colors
    combined_points = np.concatenate(all_points, axis=0)
    combined_colors = np.concatenate(all_colors, axis=0)
    
    print(f"\n📊 Results:")
    print(f"   Total camera poses: {len(merged_poses)}")
    print(f"   Total 3D points: {len(combined_points):,}")
    
    # Save trajectory
    trajectory_path = output_dir / "trajectory.txt"
    save_trajectory_txt(merged_poses, trajectory_path, image_files)
    
    # Save camera poses JSON
    poses_path = output_dir / "camera_poses.json"
    save_camera_poses_json(merged_poses, batch_results[0]['focals'], poses_path)
    
    # Save point cloud PLY
    ply_path = output_dir / "point_cloud.ply"
    save_point_cloud_ply(combined_points, combined_colors, ply_path)
    
    # Save numpy arrays
    np.save(output_dir / "points.npy", combined_points)
    np.save(output_dir / "colors.npy", combined_colors)
    print(f"✅ NumPy arrays saved: points.npy, colors.npy")
    
    # Save summary
    import json
    summary = {
        "num_images": len(image_files),
        "num_batches": num_batches,
        "batch_size": args.batch_size,
        "overlap": args.overlap,
        "image_resolution": args.image_size,
        "total_poses": len(merged_poses),
        "total_points": int(len(combined_points))
    }
    
    with open(output_dir / "batch_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n{'='*60}")
    print("✅ Batch processing complete!")
    print(f"   Output: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

