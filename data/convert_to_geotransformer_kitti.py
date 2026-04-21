#!/usr/bin/env python3
"""
Convert a raw dataset like:

raw_root/
  train/<scene>/fragments/cloud_bin_0.ply
  train/<scene>/poses/cloud_bin_0.txt
  ...
  test/<scene>/fragments/cloud_bin_0.ply
  test/<scene>/poses/cloud_bin_0.txt
  ...

into a GeoTransformer KITTI-loader-friendly layout:

out_root/
  metadata/
    train.pkl
    val.pkl
    test.pkl
  downsampled/
    train/<scene>/000000.npy
    test/<scene>/000000.npy
    ...

Notes
-----
- The GeoTransformer KITTI loader uses the metadata file paths and np.load(...),
  so downsampled/.../*.npy + metadata/*.pkl is enough.
- If a pose txt has only 3 numbers, this script interprets them as XYZ translation
  with identity rotation.
- By default:
    * pose convention = world_from_sensor
    * pair mode = consecutive
    * val split = 10% of generated training pairs
"""

import argparse
import pickle
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def read_ply_xyz(path: Path) -> np.ndarray:
    try:
        import open3d as o3d
    except ImportError as e:
        raise ImportError(
            "open3d is required to read .ply files. Install it with:\n"
            "  pip install open3d"
        ) from e

    pcd = o3d.io.read_point_cloud(str(path))
    points = np.asarray(pcd.points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"{path} did not produce an Nx3 point cloud.")
    return points


def frame_id_from_stem(stem: str) -> int:
    m = re.search(r"(\d+)$", stem)
    if m is None:
        raise ValueError(
            f"Could not extract a numeric frame id from '{stem}'. "
            "Expected something like cloud_bin_123."
        )
    return int(m.group(1))


def quat_to_rot(q: np.ndarray, order: str) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    if order == "xyzw":
        x, y, z, w = q
    elif order == "wxyz":
        w, x, y, z = q
    else:
        raise ValueError(f"Unsupported quaternion order: {order}")

    n = np.linalg.norm([w, x, y, z])
    if n == 0:
        raise ValueError("Zero quaternion.")
    w, x, y, z = w / n, x / n, y / n, z / n

    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def load_pose_txt(path: Path, pose_format: str = "auto") -> np.ndarray:
    text = path.read_text().replace(",", " ")
    vals = np.fromstring(text, sep=" ", dtype=np.float64)

    if pose_format == "auto":
        if vals.size == 16:
            pose_format = "matrix_4x4"
        elif vals.size == 12:
            pose_format = "matrix_3x4"
        elif vals.size == 3:
            pose_format = "xyz"
        else:
            raise ValueError(
                f"Could not auto-detect pose format for {path}. "
                f"Found {vals.size} numbers. Use --pose-format explicitly."
            )

    T = np.eye(4, dtype=np.float64)

    if pose_format == "matrix_4x4":
        T = vals.reshape(4, 4)
    elif pose_format == "matrix_3x4":
        T[:3, :4] = vals.reshape(3, 4)
    elif pose_format == "xyz":
        T[:3, 3] = vals[:3]
    elif pose_format == "xyz_qxyzw":
        if vals.size != 7:
            raise ValueError(f"{path} does not contain 7 numbers for xyz_qxyzw.")
        T[:3, :3] = quat_to_rot(vals[3:], order="xyzw")
        T[:3, 3] = vals[:3]
    elif pose_format == "xyz_qwxyz":
        if vals.size != 7:
            raise ValueError(f"{path} does not contain 7 numbers for xyz_qwxyz.")
        T[:3, :3] = quat_to_rot(vals[3:], order="wxyz")
        T[:3, 3] = vals[:3]
    else:
        raise ValueError(f"Unsupported pose format: {pose_format}")

    return T


def relative_transform(
    ref_pose: np.ndarray,
    src_pose: np.ndarray,
    pose_convention: str = "world_from_sensor",
) -> np.ndarray:
    """
    Return transform that maps SOURCE -> REFERENCE.

    pose_convention:
      - world_from_sensor: pose is T_world_sensor, so:
            T_ref_src = inv(T_world_ref) @ T_world_src
      - sensor_from_world: pose is T_sensor_world, so:
            T_ref_src = T_ref_world @ inv(T_src_world)
    """
    if pose_convention == "world_from_sensor":
        return np.linalg.inv(ref_pose) @ src_pose
    if pose_convention == "sensor_from_world":
        return ref_pose @ np.linalg.inv(src_pose)
    raise ValueError(f"Unsupported pose convention: {pose_convention}")


def make_pairs(frame_ids: List[int], pair_mode: str, max_pair_gap: int) -> List[Tuple[int, int]]:
    frame_ids = sorted(frame_ids)
    pairs: List[Tuple[int, int]] = []

    if pair_mode == "consecutive":
        for i in range(len(frame_ids) - 1):
            pairs.append((frame_ids[i], frame_ids[i + 1]))
    elif pair_mode == "window":
        for i in range(len(frame_ids)):
            for j in range(i + 1, min(i + 1 + max_pair_gap, len(frame_ids))):
                pairs.append((frame_ids[i], frame_ids[j]))
    elif pair_mode == "all":
        for i in range(len(frame_ids)):
            for j in range(i + 1, len(frame_ids)):
                pairs.append((frame_ids[i], frame_ids[j]))
    else:
        raise ValueError(f"Unsupported pair_mode: {pair_mode}")

    return pairs


def scene_dirs(raw_root: Path, split: str) -> List[Path]:
    split_dir = raw_root / split
    if not split_dir.exists():
        return []
    return sorted([p for p in split_dir.iterdir() if p.is_dir()])


def build_frame_index(scene_dir: Path) -> Dict[int, Dict[str, Path]]:
    fragments_dir = scene_dir / "fragments"
    poses_dir = scene_dir / "poses"

    if not fragments_dir.exists():
        raise FileNotFoundError(f"Missing fragments dir: {fragments_dir}")
    if not poses_dir.exists():
        raise FileNotFoundError(f"Missing poses dir: {poses_dir}")

    cloud_files = sorted(fragments_dir.glob("*.ply"))
    if not cloud_files:
        raise FileNotFoundError(f"No .ply files found in {fragments_dir}")

    index: Dict[int, Dict[str, Path]] = {}
    for cloud_path in cloud_files:
        frame_id = frame_id_from_stem(cloud_path.stem)
        pose_path = poses_dir / f"{cloud_path.stem}.txt"
        if not pose_path.exists():
            raise FileNotFoundError(f"Missing pose file for {cloud_path.name}: {pose_path}")
        index[frame_id] = {"cloud": cloud_path, "pose": pose_path}
    return index


def convert_clouds_for_scene(
    out_root: Path,
    split: str,
    scene_name: str,
    index: Dict[int, Dict[str, Path]],
) -> Dict[int, str]:
    """
    Convert .ply clouds to .npy and return metadata-relative paths.
    """
    rel_paths: Dict[int, str] = {}
    out_scene_dir = out_root / "downsampled" / split / scene_name
    out_scene_dir.mkdir(parents=True, exist_ok=True)

    for frame_id, item in index.items():
        out_file = out_scene_dir / f"{frame_id:06d}.npy"
        if not out_file.exists():
            points = read_ply_xyz(item["cloud"])
            np.save(out_file, points.astype(np.float32))
        rel_paths[frame_id] = str(out_file.relative_to(out_root))
    return rel_paths


def build_metadata_for_split(
    raw_root: Path,
    out_root: Path,
    split: str,
    pose_format: str,
    pose_convention: str,
    pair_mode: str,
    max_pair_gap: int,
) -> List[dict]:
    metadata: List[dict] = []

    for scene_dir in scene_dirs(raw_root, split):
        scene_name = scene_dir.name
        try:
            index = build_frame_index(scene_dir)
        except FileNotFoundError as e:
            print(f"[WARN] Skipping scene '{scene_name}' in split '{split}': {e}")
            continue

        frame_ids = sorted(index.keys())
        if len(frame_ids) < 2:
            print(f"[WARN] Skipping scene '{scene_name}' in split '{split}': fewer than 2 frames.")
            continue

        npy_paths = convert_clouds_for_scene(out_root, split, scene_name, index)
        pairs = make_pairs(frame_ids, pair_mode=pair_mode, max_pair_gap=max_pair_gap)

        for ref_frame, src_frame in pairs:
            ref_pose = load_pose_txt(index[ref_frame]["pose"], pose_format=pose_format)
            src_pose = load_pose_txt(index[src_frame]["pose"], pose_format=pose_format)
            transform = relative_transform(
                ref_pose=ref_pose,
                src_pose=src_pose,
                pose_convention=pose_convention,
            ).astype(np.float32)

            metadata.append(
                {
                    "seq_id": f"{split}/{scene_name}",
                    "frame0": int(ref_frame),   # reference frame
                    "frame1": int(src_frame),   # source frame
                    "pcd0": npy_paths[ref_frame],
                    "pcd1": npy_paths[src_frame],
                    "transform": transform,     # source -> reference
                }
            )

    return metadata


def split_train_val(train_meta: List[dict], val_ratio: float, seed: int) -> Tuple[List[dict], List[dict]]:
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("--val-ratio must be in [0, 1).")

    if len(train_meta) == 0:
        return [], []

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_meta))
    n_val = int(round(len(train_meta) * val_ratio))
    val_idx = set(perm[:n_val].tolist())

    train_out, val_out = [], []
    for i, item in enumerate(train_meta):
        (val_out if i in val_idx else train_out).append(item)
    return train_out, val_out


def save_pickle(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)

    parser.add_argument(
        "--pose-format",
        type=str,
        default="auto",
        choices=[
            "auto",
            "matrix_4x4",
            "matrix_3x4",
            "xyz",
            "xyz_qxyzw",
            "xyz_qwxyz",
        ],
        help="How each pose txt is stored.",
    )
    parser.add_argument(
        "--pose-convention",
        type=str,
        default="world_from_sensor",
        choices=["world_from_sensor", "sensor_from_world"],
        help="Interpretation of each pose matrix.",
    )
    parser.add_argument(
        "--pair-mode",
        type=str,
        default="consecutive",
        choices=["consecutive", "window", "all"],
        help="How to generate registration pairs inside each scene.",
    )
    parser.add_argument(
        "--max-pair-gap",
        type=int,
        default=5,
        help="Used only when --pair-mode window.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fraction of generated training pairs to move into val.pkl.",
    )
    parser.add_argument("--seed", type=int, default=7)

    args = parser.parse_args()

    train_meta_all = build_metadata_for_split(
        raw_root=args.raw_root,
        out_root=args.out_root,
        split="train",
        pose_format=args.pose_format,
        pose_convention=args.pose_convention,
        pair_mode=args.pair_mode,
        max_pair_gap=args.max_pair_gap,
    )
    test_meta = build_metadata_for_split(
        raw_root=args.raw_root,
        out_root=args.out_root,
        split="test",
        pose_format=args.pose_format,
        pose_convention=args.pose_convention,
        pair_mode=args.pair_mode,
        max_pair_gap=args.max_pair_gap,
    )

    train_meta, val_meta = split_train_val(train_meta_all, args.val_ratio, args.seed)

    save_pickle(args.out_root / "metadata" / "train.pkl", train_meta)
    save_pickle(args.out_root / "metadata" / "val.pkl", val_meta)
    save_pickle(args.out_root / "metadata" / "test.pkl", test_meta)

    print(f"Saved {len(train_meta)} train pairs")
    print(f"Saved {len(val_meta)} val pairs")
    print(f"Saved {len(test_meta)} test pairs")
    print(f"Output root: {args.out_root}")


if __name__ == "__main__":
    main()