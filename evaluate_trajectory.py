#!/usr/bin/env python3
"""
Trajectory Evaluation Script - ATE and RPE Metrics
===================================================
Compares estimated trajectory with ground truth using:
- ATE (Absolute Trajectory Error): Global alignment error
- RPE (Relative Pose Error): Local drift error

Usage:
    python evaluate_trajectory.py --est trajectory_tum.txt --gt groundtruth.txt
"""

import numpy as np
import argparse
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt


def load_trajectory(filepath, quat_format='xyzw'):
    """Load trajectory from file, auto-detecting format.
    
    Supported formats:
    - TUM format: timestamp tx ty tz qx qy qz qw (8 columns)
    - XYWZ format: timestamp tx ty tz qx qy qw qz (8 columns, your ground truth)
    - Simple XYZ: timestamp tx ty tz (4 columns)
    - XYZ only: tx ty tz (3 columns)
    
    Args:
        filepath: Path to trajectory file
        quat_format: 'xyzw' (standard TUM) or 'xywz' (your ground truth format)
    """
    poses = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('#') or len(line) == 0:
                continue
            parts = line.split()
            
            if len(parts) >= 8:
                # 8-column format with quaternion
                timestamp = float(parts[0])
                tx, ty, tz = float(parts[1]), float(parts[2]), float(parts[3])
                
                if quat_format == 'xywz':
                    # Your format: qx qy qw qz -> convert to standard xyzw
                    qx, qy, qw, qz = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
                else:
                    # Standard TUM: qx qy qz qw
                    qx, qy, qz, qw = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
                
                poses.append({
                    'timestamp': timestamp,
                    'position': np.array([tx, ty, tz]),
                    'quaternion': np.array([qx, qy, qz, qw]),  # Always store as xyzw
                    'has_rotation': True
                })
            elif len(parts) >= 4:
                # Simple format: timestamp tx ty tz
                timestamp = float(parts[0])
                tx, ty, tz = float(parts[1]), float(parts[2]), float(parts[3])
                poses.append({
                    'timestamp': timestamp,
                    'position': np.array([tx, ty, tz]),
                    'quaternion': np.array([0, 0, 0, 1]),
                    'has_rotation': False
                })
            elif len(parts) >= 3:
                # XYZ only
                tx, ty, tz = float(parts[0]), float(parts[1]), float(parts[2])
                poses.append({
                    'timestamp': len(poses),
                    'position': np.array([tx, ty, tz]),
                    'quaternion': np.array([0, 0, 0, 1]),
                    'has_rotation': False
                })
    
    # Report
    if len(poses) > 0:
        has_rot = poses[0].get('has_rotation', False)
        if has_rot:
            fmt = "TUM" if quat_format == 'xyzw' else "XYWZ (custom)"
            print(f"   Format: {fmt} with quaternions")
        else:
            print(f"   Format: Simple XYZ (position only)")
    
    return poses


def poses_to_matrices(poses):
    """Convert list of poses to 4x4 transformation matrices."""
    matrices = []
    for pose in poses:
        T = np.eye(4)
        T[:3, 3] = pose['position']
        rot = Rotation.from_quat(pose['quaternion'])  # scipy expects [x,y,z,w]
        T[:3, :3] = rot.as_matrix()
        matrices.append(T)
    return matrices


def align_trajectories_umeyama(est_positions, gt_positions):
    """
    Align estimated trajectory to ground truth using Umeyama method.
    Returns: scale, rotation, translation
    """
    # Center the point clouds
    est_mean = np.mean(est_positions, axis=0)
    gt_mean = np.mean(gt_positions, axis=0)
    
    est_centered = est_positions - est_mean
    gt_centered = gt_positions - gt_mean
    
    # Compute scale
    est_scale = np.sqrt(np.sum(est_centered ** 2) / len(est_positions))
    gt_scale = np.sqrt(np.sum(gt_centered ** 2) / len(gt_positions))
    scale = gt_scale / est_scale
    
    # Compute rotation using SVD
    H = est_centered.T @ gt_centered
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    
    # Handle reflection case
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    
    # Compute translation
    t = gt_mean - scale * R @ est_mean
    
    return scale, R, t


def transform_trajectory(positions, scale, R, t):
    """Apply transformation to trajectory positions."""
    return scale * (R @ positions.T).T + t


def compute_ate(est_positions, gt_positions):
    """
    Compute Absolute Trajectory Error (ATE).
    Returns: RMSE, mean, median, std, max
    """
    # Align trajectories
    scale, R, t = align_trajectories_umeyama(est_positions, gt_positions)
    aligned_est = transform_trajectory(est_positions, scale, R, t)
    
    # Compute errors
    errors = np.linalg.norm(aligned_est - gt_positions, axis=1)
    
    return {
        'rmse': np.sqrt(np.mean(errors ** 2)),
        'mean': np.mean(errors),
        'median': np.median(errors),
        'std': np.std(errors),
        'max': np.max(errors),
        'min': np.min(errors),
        'scale': scale,
        'aligned_est': aligned_est
    }


def compute_rpe(est_matrices, gt_matrices, delta=1):
    """
    Compute Relative Pose Error (RPE).
    delta: Frame difference for relative error computation
    Returns: translation error (RMSE), rotation error (degrees)
    """
    trans_errors = []
    rot_errors = []
    
    for i in range(len(est_matrices) - delta):
        # Relative motion from ground truth
        gt_rel = np.linalg.inv(gt_matrices[i]) @ gt_matrices[i + delta]
        
        # Relative motion from estimate
        est_rel = np.linalg.inv(est_matrices[i]) @ est_matrices[i + delta]
        
        # Error = inverse(gt_rel) @ est_rel
        error = np.linalg.inv(gt_rel) @ est_rel
        
        # Translation error
        trans_error = np.linalg.norm(error[:3, 3])
        trans_errors.append(trans_error)
        
        # Rotation error (in degrees)
        rot_error_matrix = error[:3, :3]
        # Angle from rotation matrix: cos(theta) = (trace(R) - 1) / 2
        trace = np.trace(rot_error_matrix)
        cos_angle = (trace - 1) / 2
        cos_angle = np.clip(cos_angle, -1, 1)  # Numerical stability
        rot_error_rad = np.arccos(cos_angle)
        rot_errors.append(np.degrees(rot_error_rad))
    
    return {
        'trans_rmse': np.sqrt(np.mean(np.array(trans_errors) ** 2)),
        'trans_mean': np.mean(trans_errors),
        'trans_median': np.median(trans_errors),
        'trans_std': np.std(trans_errors),
        'rot_rmse': np.sqrt(np.mean(np.array(rot_errors) ** 2)),
        'rot_mean': np.mean(rot_errors),
        'rot_median': np.median(rot_errors),
        'rot_std': np.std(rot_errors),
        'delta': delta
    }


def plot_trajectories(est_positions, gt_positions, aligned_est, output_path):
    """Plot 2D trajectory comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # XY plane
    axes[0].plot(gt_positions[:, 0], gt_positions[:, 1], 'b-', label='Ground Truth', linewidth=2)
    axes[0].plot(aligned_est[:, 0], aligned_est[:, 1], 'r--', label='Estimated (aligned)', linewidth=2)
    axes[0].set_xlabel('X (m)')
    axes[0].set_ylabel('Y (m)')
    axes[0].set_title('XY Plane')
    axes[0].legend()
    axes[0].axis('equal')
    axes[0].grid(True)
    
    # XZ plane
    axes[1].plot(gt_positions[:, 0], gt_positions[:, 2], 'b-', label='Ground Truth', linewidth=2)
    axes[1].plot(aligned_est[:, 0], aligned_est[:, 2], 'r--', label='Estimated (aligned)', linewidth=2)
    axes[1].set_xlabel('X (m)')
    axes[1].set_ylabel('Z (m)')
    axes[1].set_title('XZ Plane')
    axes[1].legend()
    axes[1].axis('equal')
    axes[1].grid(True)
    
    # YZ plane
    axes[2].plot(gt_positions[:, 1], gt_positions[:, 2], 'b-', label='Ground Truth', linewidth=2)
    axes[2].plot(aligned_est[:, 1], aligned_est[:, 2], 'r--', label='Estimated (aligned)', linewidth=2)
    axes[2].set_xlabel('Y (m)')
    axes[2].set_ylabel('Z (m)')
    axes[2].set_title('YZ Plane')
    axes[2].legend()
    axes[2].axis('equal')
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ Trajectory plot saved: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate trajectory using ATE and RPE")
    parser.add_argument("--est", type=str, required=True, help="Estimated trajectory file (TUM format)")
    parser.add_argument("--gt", type=str, required=True, help="Ground truth trajectory file")
    parser.add_argument("--output_dir", type=str, default=".", help="Output directory for results")
    parser.add_argument("--delta", type=int, default=1, help="Frame delta for RPE computation")
    parser.add_argument("--gt_format", type=str, default="xywz", choices=['xyzw', 'xywz'],
                        help="Ground truth quaternion format: 'xyzw' (TUM standard) or 'xywz' (your format, default)")
    args = parser.parse_args()
    
    print("="*60)
    print("📊 Trajectory Evaluation - ATE & RPE")
    print("="*60)
    
    # Load trajectories
    print(f"\n📁 Loading estimated trajectory...")
    est_poses = load_trajectory(args.est, quat_format='xyzw')  # TUM standard
    print(f"   Loaded: {len(est_poses)} poses")
    
    print(f"\n📁 Loading ground truth trajectory...")
    gt_poses = load_trajectory(args.gt, quat_format=args.gt_format)
    print(f"   Loaded: {len(gt_poses)} poses")
    
    # Ensure same length
    min_len = min(len(est_poses), len(gt_poses))
    if len(est_poses) != len(gt_poses):
        print(f"   ⚠️ Length mismatch, using first {min_len} poses")
    
    est_poses = est_poses[:min_len]
    gt_poses = gt_poses[:min_len]
    
    # Extract positions
    est_positions = np.array([p['position'] for p in est_poses])
    gt_positions = np.array([p['position'] for p in gt_poses])
    
    # Convert to matrices
    est_matrices = poses_to_matrices(est_poses)
    gt_matrices = poses_to_matrices(gt_poses)
    
    # Compute ATE
    print(f"\n📐 Computing ATE (Absolute Trajectory Error)...")
    ate = compute_ate(est_positions, gt_positions)
    
    print(f"\n{'='*40}")
    print("ATE Results (after Sim(3) alignment):")
    print(f"{'='*40}")
    print(f"   RMSE:   {ate['rmse']:.4f} m")
    print(f"   Mean:   {ate['mean']:.4f} m")
    print(f"   Median: {ate['median']:.4f} m")
    print(f"   Std:    {ate['std']:.4f} m")
    print(f"   Max:    {ate['max']:.4f} m")
    print(f"   Min:    {ate['min']:.4f} m")
    print(f"   Scale:  {ate['scale']:.4f}")
    
    # Compute RPE
    print(f"\n📐 Computing RPE (Relative Pose Error, delta={args.delta})...")
    rpe = compute_rpe(est_matrices, gt_matrices, delta=args.delta)
    
    print(f"\n{'='*40}")
    print(f"RPE Results (delta = {rpe['delta']} frames):")
    print(f"{'='*40}")
    print(f"   Translation RMSE:   {rpe['trans_rmse']:.4f} m")
    print(f"   Translation Mean:   {rpe['trans_mean']:.4f} m")
    print(f"   Translation Median: {rpe['trans_median']:.4f} m")
    print(f"   Rotation RMSE:      {rpe['rot_rmse']:.4f} deg")
    print(f"   Rotation Mean:      {rpe['rot_mean']:.4f} deg")
    print(f"   Rotation Median:    {rpe['rot_median']:.4f} deg")
    
    # Plot trajectories
    plot_path = f"{args.output_dir}/trajectory_comparison.png"
    plot_trajectories(est_positions, gt_positions, ate['aligned_est'], plot_path)
    
    # Save results to file
    results_path = f"{args.output_dir}/evaluation_results.txt"
    with open(results_path, 'w') as f:
        f.write("Trajectory Evaluation Results\n")
        f.write("="*40 + "\n\n")
        f.write(f"Estimated trajectory: {args.est}\n")
        f.write(f"Ground truth: {args.gt}\n")
        f.write(f"Number of poses: {min_len}\n\n")
        f.write("ATE (Absolute Trajectory Error):\n")
        f.write(f"  RMSE:   {ate['rmse']:.6f} m\n")
        f.write(f"  Mean:   {ate['mean']:.6f} m\n")
        f.write(f"  Median: {ate['median']:.6f} m\n")
        f.write(f"  Std:    {ate['std']:.6f} m\n")
        f.write(f"  Max:    {ate['max']:.6f} m\n")
        f.write(f"  Scale:  {ate['scale']:.6f}\n\n")
        f.write(f"RPE (Relative Pose Error, delta={rpe['delta']}):\n")
        f.write(f"  Trans RMSE:   {rpe['trans_rmse']:.6f} m\n")
        f.write(f"  Trans Mean:   {rpe['trans_mean']:.6f} m\n")
        f.write(f"  Rot RMSE:     {rpe['rot_rmse']:.6f} deg\n")
        f.write(f"  Rot Mean:     {rpe['rot_mean']:.6f} deg\n")
    
    print(f"\n✅ Results saved: {results_path}")
    print(f"\n{'='*60}")
    print("✅ Evaluation complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
