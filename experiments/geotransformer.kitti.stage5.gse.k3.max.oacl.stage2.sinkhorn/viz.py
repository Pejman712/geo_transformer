import argparse
import re
import time
from pathlib import Path

import numpy as np
import torch

from geotransformer.utils.data import registration_collate_fn_stack_mode
from geotransformer.utils.torch import to_cuda
from geotransformer.utils.open3d import make_open3d_point_cloud, draw_geometries

from config import make_cfg
from model import create_model


def make_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--npy_dir",
        default="/scratch/work/habibip1/dlnonrep/lib/iilab/GeoTransformer/data/testviz",
    )
    parser.add_argument(
        "--weights",
        default="/scratch/work/habibip1/dlnonrep/lib/iilab/GeoTransformer/output/geotransformer.kitti.stage5.gse.k3.max.oacl.stage2.sinkhorn/snapshots/epoch-6.pth.tar",
    )
    parser.add_argument("--pattern", default="*.npy", help="glob pattern for point cloud files")
    parser.add_argument("--map_file", default="map.npy", help="output merged map file")
    parser.add_argument("--poses_file", default="poses.npy", help="output global poses file")
    parser.add_argument("--pairwise_file", default="pairwise_transforms.npy", help="output pairwise transforms file")
    parser.add_argument("--visualize", action="store_true", help="visualize final merged map")

    # speed-related options
    parser.add_argument(
        "--max_points",
        type=int,
        default=None,
        help="max number of points used for registration per scan; full scan is still used for final map",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="use mixed precision inference for speed",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="print timing for loading and pairwise registration",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="random seed for point subsampling",
    )
    return parser


def natural_key(path):
    s = str(path)
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def load_points(npy_file):
    points = np.load(npy_file).astype(np.float32)
    return points


def maybe_downsample_points(points, max_points, rng):
    if max_points is None or len(points) <= max_points:
        return points
    indices = rng.choice(len(points), size=max_points, replace=False)
    return points[indices]


def build_data_dict(src_points, ref_points):
    src_feats = np.ones_like(src_points[:, :1], dtype=np.float32)
    ref_feats = np.ones_like(ref_points[:, :1], dtype=np.float32)

    data_dict = {
        "ref_points": ref_points.astype(np.float32),
        "src_points": src_points.astype(np.float32),
        "ref_feats": ref_feats,
        "src_feats": src_feats,
        # Some GeoTransformer variants expect this key even during inference.
        "transform": np.eye(4, dtype=np.float32),
    }
    return data_dict


def transform_points(points, transform):
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    return points @ rotation.T + translation


def get_neighbor_limits(cfg):
    num_stages = cfg.backbone.num_stages
    default_neighbor_limits = [38, 36, 36, 38]
    if len(default_neighbor_limits) == num_stages:
        return default_neighbor_limits
    return [38] * num_stages


def to_numpy_transform(estimated_transform):
    if isinstance(estimated_transform, torch.Tensor):
        estimated_transform = estimated_transform.detach().cpu().numpy()

    estimated_transform = np.asarray(estimated_transform, dtype=np.float32)

    if estimated_transform.ndim == 3:
        estimated_transform = estimated_transform[0]

    return estimated_transform


@torch.no_grad()
def register_pair(model, cfg, src_points, ref_points, use_amp=False):
    data_dict = build_data_dict(src_points, ref_points)

    data_dict = registration_collate_fn_stack_mode(
        [data_dict],
        cfg.backbone.num_stages,
        cfg.backbone.init_voxel_size,
        cfg.backbone.init_radius,
        get_neighbor_limits(cfg),
    )

    data_dict = to_cuda(data_dict)

    with torch.cuda.amp.autocast(enabled=use_amp):
        output_dict = model(data_dict)

    estimated_transform = to_numpy_transform(output_dict["estimated_transform"])
    return estimated_transform


def main():
    parser = make_parser()
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this script.")

    torch.backends.cudnn.benchmark = True

    npy_files = sorted(Path(args.npy_dir).glob(args.pattern), key=natural_key)
    if len(npy_files) < 2:
        raise ValueError(f"Need at least 2 files in {args.npy_dir}, found {len(npy_files)}")

    print("Found files:")
    for f in npy_files:
        print(f"  {f}")

    cfg = make_cfg()
    print(f"Backbone num_stages: {cfg.backbone.num_stages}")
    print(f"Neighbor limits: {get_neighbor_limits(cfg)}")
    print(f"Mixed precision: {args.amp}")
    print(f"Registration max_points: {args.max_points}")

    model = create_model(cfg).cuda()
    model.eval()

    state_dict = torch.load(args.weights, map_location="cpu")
    if "model" in state_dict:
        model.load_state_dict(state_dict["model"])
    else:
        model.load_state_dict(state_dict)

    # preload all scans once to avoid repeated disk I/O
    t_load0 = time.perf_counter()
    all_points_full = [load_points(f) for f in npy_files]
    t_load1 = time.perf_counter()
    print(f"Preloaded {len(all_points_full)} scans in {t_load1 - t_load0:.3f}s")

    # make registration copies (optionally downsampled)
    rng = np.random.default_rng(args.seed)
    all_points_reg = [maybe_downsample_points(points, args.max_points, rng) for points in all_points_full]

    # map is built in the coordinate frame of the first scan
    merged_points = [all_points_full[0]]

    # global_poses[i] = transform from scan i to map frame (scan 0 frame)
    global_poses = [np.eye(4, dtype=np.float32)]

    # pairwise_transforms[i-1] = transform from scan i to scan i-1
    pairwise_transforms = []

    total_register_time = 0.0
    total_transform_time = 0.0

    for i in range(1, len(npy_files)):
        ref_file = npy_files[i - 1]
        src_file = npy_files[i]

        ref_points_reg = all_points_reg[i - 1]
        src_points_reg = all_points_reg[i]

        src_points_full = all_points_full[i]

        t0 = time.perf_counter()
        estimated_transform = register_pair(
            model=model,
            cfg=cfg,
            src_points=src_points_reg,
            ref_points=ref_points_reg,
            use_amp=args.amp,
        )
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        prev_pose = global_poses[-1]
        curr_pose = prev_pose @ estimated_transform

        src_points_in_map = transform_points(src_points_full, curr_pose)
        t2 = time.perf_counter()

        global_poses.append(curr_pose.astype(np.float32))
        pairwise_transforms.append(estimated_transform.astype(np.float32))
        merged_points.append(src_points_in_map.astype(np.float32))

        register_time = t1 - t0
        transform_time = t2 - t1
        total_register_time += register_time
        total_transform_time += transform_time

        print(f"[{i}/{len(npy_files) - 1}] {src_file.name} -> {ref_file.name}")
        print(f"  ref points used for registration: {len(ref_points_reg)}")
        print(f"  src points used for registration: {len(src_points_reg)}")
        print(f"  src full points added to map:     {len(src_points_full)}")
        print("  Estimated source->target transform:")
        print(estimated_transform)

        if args.profile:
            print(f"  registration time: {register_time:.3f}s")
            print(f"  map transform time: {transform_time:.3f}s")
        print()

    merged_points = np.concatenate(merged_points, axis=0)
    global_poses = np.stack(global_poses, axis=0)

    if len(pairwise_transforms) > 0:
        pairwise_transforms = np.stack(pairwise_transforms, axis=0)
    else:
        pairwise_transforms = np.empty((0, 4, 4), dtype=np.float32)

    np.save(args.map_file, merged_points)
    np.save(args.poses_file, global_poses)
    np.save(args.pairwise_file, pairwise_transforms)

    print(f"Saved merged map to: {args.map_file}")
    print(f"Saved global poses to: {args.poses_file}")
    print(f"Saved pairwise transforms to: {args.pairwise_file}")
    print(f"Merged map shape: {merged_points.shape}")
    print(f"Global poses shape: {global_poses.shape}")
    print(f"Total registration time: {total_register_time:.3f}s")
    print(f"Total map transform time: {total_transform_time:.3f}s")

    if args.visualize:
        map_pcd = make_open3d_point_cloud(merged_points)
        draw_geometries(map_pcd)


if __name__ == "__main__":
    main()