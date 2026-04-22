import argparse
import re
from pathlib import Path

import torch
import numpy as np

from geotransformer.utils.data import registration_collate_fn_stack_mode
from geotransformer.utils.torch import to_cuda, release_cuda
from geotransformer.utils.open3d import make_open3d_point_cloud, draw_geometries

from config import make_cfg
from model import create_model


def make_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npy_dir", default="/scratch/work/habibip1/dlnonrep/lib/iilab/GeoTransformer/data/iilabs_kitti_like/downsampled/test/livox_loop")
    parser.add_argument("--weights", default="/scratch/work/habibip1/dlnonrep/lib/iilab/GeoTransformer/output/geotransformer.kitti.stage5.gse.k3.max.oacl.stage2.sinkhorn/snapshots/epoch-1.pth.tar")
    parser.add_argument("--pattern", default="*.npy", help="glob pattern for point cloud files")
    parser.add_argument("--map_file", default="map.npy", help="output merged map file")
    parser.add_argument("--poses_file", default="poses.npy", help="output global poses file")
    parser.add_argument("--pairwise_file", default="pairwise_transforms.npy", help="output pairwise transforms file")
    parser.add_argument("--visualize", action="store_true", help="visualize final merged map")
    return parser


def natural_key(path):
    s = str(path)
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def load_points(npy_file):
    points = np.load(npy_file).astype(np.float32)
    return points


def build_data_dict(src_points, ref_points):
    src_feats = np.ones_like(src_points[:, :1], dtype=np.float32)
    ref_feats = np.ones_like(ref_points[:, :1], dtype=np.float32)

    data_dict = {
        "ref_points": ref_points.astype(np.float32),
        "src_points": src_points.astype(np.float32),
        "ref_feats": ref_feats,
        "src_feats": src_feats,
    }
    return data_dict


def transform_points(points, transform):
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    return points @ rotation.T + translation


@torch.no_grad()
def register_pair(model, cfg, src_points, ref_points):
    data_dict = build_data_dict(src_points, ref_points)

    neighbor_limits = [38, 36, 36, 38]  # default setting in 3DMatch
    data_dict = registration_collate_fn_stack_mode(
        [data_dict],
        cfg.backbone.num_stages,
        cfg.backbone.init_voxel_size,
        cfg.backbone.init_radius,
        neighbor_limits,
    )

    data_dict = to_cuda(data_dict)
    output_dict = model(data_dict)

    output_dict = release_cuda(output_dict)

    estimated_transform = output_dict["estimated_transform"]
    estimated_transform = np.asarray(estimated_transform, dtype=np.float32)

    return estimated_transform


def main():
    parser = make_parser()
    args = parser.parse_args()

    npy_files = sorted(Path(args.npy_dir).glob(args.pattern), key=natural_key)
    if len(npy_files) < 2:
        raise ValueError(f"Need at least 2 files in {args.npy_dir}, found {len(npy_files)}")

    print("Found files:")
    for f in npy_files:
        print(f"  {f}")

    cfg = make_cfg()

    # prepare model
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this script.")

    model = create_model(cfg).cuda()
    model.eval()

    state_dict = torch.load(args.weights, map_location="cpu")
    if "model" in state_dict:
        model.load_state_dict(state_dict["model"])
    else:
        model.load_state_dict(state_dict)

    # map is built in the coordinate frame of the first scan
    first_points = load_points(npy_files[0])
    merged_points = [first_points]

    # global_poses[i] = transform from scan i to map frame (scan 0 frame)
    global_poses = [np.eye(4, dtype=np.float32)]

    # pairwise_transforms[i-1] = transform from scan i to scan i-1
    pairwise_transforms = []

    for i in range(1, len(npy_files)):
        ref_file = npy_files[i - 1]   # previous scan = target/reference
        src_file = npy_files[i]       # current scan = source

        ref_points = load_points(ref_file)
        src_points = load_points(src_file)

        # IMPORTANT:
        # model returns transform from source -> target
        # here: current scan -> previous scan
        estimated_transform = register_pair(model, cfg, src_points, ref_points)

        # previous scan pose in map frame
        prev_pose = global_poses[-1]

        # current scan pose in map frame
        # T_curr->map = T_prev->map @ T_curr->prev
        curr_pose = prev_pose @ estimated_transform

        global_poses.append(curr_pose.astype(np.float32))
        pairwise_transforms.append(estimated_transform.astype(np.float32))

        # transform current scan into map frame and append
        src_points_in_map = transform_points(src_points, curr_pose)
        merged_points.append(src_points_in_map.astype(np.float32))

        print(f"[{i}/{len(npy_files)-1}] {src_file.name} -> {ref_file.name}")
        print("Estimated source->target transform:")
        print(estimated_transform)
        print()

    merged_points = np.concatenate(merged_points, axis=0)
    global_poses = np.stack(global_poses, axis=0)
    pairwise_transforms = np.stack(pairwise_transforms, axis=0)

    np.save(args.map_file, merged_points)
    np.save(args.poses_file, global_poses)
    np.save(args.pairwise_file, pairwise_transforms)

    print(f"Saved merged map to: {args.map_file}")
    print(f"Saved global poses to: {args.poses_file}")
    print(f"Saved pairwise transforms to: {args.pairwise_file}")
    print(f"Merged map shape: {merged_points.shape}")
    print(f"Global poses shape: {global_poses.shape}")

    if args.visualize:
        map_pcd = make_open3d_point_cloud(merged_points)
        draw_geometries(map_pcd)


if __name__ == "__main__":
    main()