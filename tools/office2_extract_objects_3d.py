"""Export individual furniture observations from Replica office2 as RGB PLY."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import yaml


WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_2D = WORKSPACE / "pointcloud_results/office2_instance_2d"
DEFAULT_CAMERA = WORKSPACE / "configs/office2_camera.yaml"
FURNITURE = {"chair", "couch", "dining table"}
EXAMPLES = {(225, 0), (225, 6), (1525, 0)}


def largest_surface(depth, valid, depth_jump):
    """Keep the largest four-connected component with continuous depth."""
    pixel_ids = np.full(valid.shape, -1, dtype=np.int32)
    pixel_ids[valid] = np.arange(valid.sum(), dtype=np.int32)
    horizontal = valid[:, :-1] & valid[:, 1:]
    horizontal &= np.abs(depth[:, :-1] - depth[:, 1:]) <= depth_jump
    vertical = valid[:-1, :] & valid[1:, :]
    vertical &= np.abs(depth[:-1, :] - depth[1:, :]) <= depth_jump
    starts = np.concatenate((pixel_ids[:, :-1][horizontal], pixel_ids[:-1, :][vertical]))
    ends = np.concatenate((pixel_ids[:, 1:][horizontal], pixel_ids[1:, :][vertical]))
    count = int(valid.sum())
    graph = coo_matrix((np.ones(len(starts), dtype=np.uint8), (starts, ends)), shape=(count, count))
    _, labels = connected_components(graph, directed=False)
    rows, columns = np.nonzero(valid)
    largest = labels == np.bincount(labels).argmax()
    return rows[largest], columns[largest]


def save_ply(path, points, rgb, coordinate_system="Replica office2 world"):
    vertices = np.empty(len(points), dtype=[
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    for index, key in enumerate(("x", "y", "z")):
        vertices[key] = points[:, index]
    for index, key in enumerate(("red", "green", "blue")):
        vertices[key] = rgb[:, index]
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"comment {coordinate_system.encode('ascii', errors='replace').decode('ascii')} coordinates in meters\n"
        f"element vertex {len(vertices)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertices.tofile(stream)


def save_preview(path, samples, coordinate_system="Replica office2 world"):
    figure = plt.figure(figsize=(4.2 * len(samples), 6.2), layout="constrained")
    for index, (description, rgb_image, rows, columns, points, colors) in enumerate(samples):
        image = np.uint8(rgb_image * 0.38)
        image[rows, columns] = colors
        margin = 24
        ax = figure.add_subplot(2, len(samples), index + 1)
        ax.imshow(image[
            max(0, rows.min()-margin):rows.max()+margin+1,
            max(0, columns.min()-margin):columns.max()+margin+1,
        ])
        ax.set_title(description, fontsize=10)
        ax.axis("off")
        ax = figure.add_subplot(2, len(samples), len(samples) + index + 1, projection="3d")
        stride = max(1, len(points) // 16000)
        ax.scatter(*points[::stride].T, c=colors[::stride] / 255, s=1.2, depthshade=False)
        lower, upper = points.min(axis=0), points.max(axis=0)
        center = (lower + upper) / 2
        radius = max(0.05, (upper - lower).max() * 0.55)
        ax.set(xlim=(center[0]-radius, center[0]+radius),
               ylim=(center[1]-radius, center[1]+radius),
               zlim=(center[2]-radius, center[2]+radius))
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=23, azim=-59)
        ax.set_axis_off()
    figure.suptitle(f"{coordinate_system} | retained RGB pixels and reconstructed 3D points")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances", type=Path, default=DEFAULT_2D / "instances.json")
    parser.add_argument("--camera-config", type=Path, default=DEFAULT_CAMERA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--coordinate-system", default="Replica office2 world", help="Name of the world coordinate system for this RGB-D sequence")
    parser.add_argument("--depth-jump", type=float, default=0.06, help="Maximum adjacent depth difference in meters")
    parser.add_argument("--min-points", type=int, default=100)
    args = parser.parse_args()
    if args.depth_jump <= 0 or args.min_points < 1:
        parser.error("Depth jump and minimum point count must be positive")
    frames = json.loads(args.instances.read_text())
    camera = yaml.safe_load(args.camera_config.read_text())["cam"]
    poses_path = Path(frames[0]["image"]).parent.parent / "traj.txt"
    poses = np.loadtxt(poses_path).reshape(-1, 4, 4)
    args.output.mkdir(parents=True, exist_ok=False)
    for category in sorted(FURNITURE):
        (args.output / category.replace(" ", "_")).mkdir()

    results, skipped, samples = [], [], []
    representative = {}
    maximum_reprojection_error = 0.0
    for frame in frames:
        furniture = [instance for instance in frame["instances"] if instance["class"] in FURNITURE]
        if not furniture:
            continue
        image_path = Path(frame["image"])
        frame_id = frame["frame_id"]
        depth_path = image_path.with_name(f"depth{frame_id:06d}.png")
        depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        expected_shape = (camera["H"], camera["W"])
        if (depth_raw is None or depth_raw.dtype != np.uint16 or depth_raw.shape != expected_shape
                or image is None or image.shape[:2] != expected_shape):
            raise ValueError(f"Invalid RGB-D pair for frame {frame_id}")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        depth = depth_raw.astype(np.float32) / camera["depth_scale"]
        rotation = poses[frame_id, :3, :3]
        translation = poses[frame_id, :3, 3]
        for instance in furniture:
            mask_path = args.instances.parent / instance["mask"]
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != expected_shape:
                raise ValueError(f"Invalid mask {mask_path}")
            valid = (mask > 0) & (depth_raw > 0) & (depth_raw < np.iinfo(np.uint16).max)
            category = instance["class"].replace(" ", "_")
            index = instance["instance_in_frame"]
            observation = {
                "frame_id": frame_id, "instance_in_frame": index, "class": instance["class"],
                "confidence": instance["confidence"], "mask": str(mask_path.resolve()),
                "depth": str(depth_path), "valid_depth_pixels": int(valid.sum()),
            }
            if np.count_nonzero(valid) < args.min_points:
                skipped.append(dict(observation, reason="insufficient valid depth"))
                continue
            rows, columns = largest_surface(depth, valid, args.depth_jump)
            if len(rows) < args.min_points:
                skipped.append(dict(observation, reason="insufficient continuous surface"))
                continue
            z = depth[rows, columns].astype(np.float64)
            points = np.column_stack(((columns - camera["cx"]) * z / camera["fx"],
                                      (rows - camera["cy"]) * z / camera["fy"], z))
            world = points @ rotation.T + translation
            restored = (world.astype(np.float32).astype(np.float64) - translation) @ rotation
            reproj_u = camera["fx"] * restored[:, 0] / restored[:, 2] + camera["cx"]
            reproj_v = camera["fy"] * restored[:, 1] / restored[:, 2] + camera["cy"]
            maximum_reprojection_error = max(maximum_reprojection_error, float(
                np.max(np.hypot(reproj_u - columns, reproj_v - rows))))
            colors = rgb[rows, columns]
            relative_path = Path(category) / f"frame{frame_id:06d}_{index:03d}.ply"
            save_ply(args.output / relative_path, world, colors, args.coordinate_system)
            results.append(dict(observation, ply=str(relative_path), points=len(rows)))
            example = (f"{category.replace('_', ' ')} | frame {frame_id:06d} | {len(rows):,} pts",
                       rgb, rows, columns, world, colors)
            if args.coordinate_system == "Replica office2 world" and (frame_id, index) in EXAMPLES:
                samples.append(example)
            elif args.coordinate_system != "Replica office2 world":
                previous = representative.get(category)
                if previous is None or instance["confidence"] > previous[0]:
                    representative[category] = (instance["confidence"], example)
    if representative:
        samples = [representative[key][1] for key in sorted(representative)]
    if samples:
        save_preview(args.output / "preview.png", samples, args.coordinate_system)
    summary = {
        "coordinate_system": f"{args.coordinate_system}, meters",
        "pose_source": str(poses_path), "camera": camera,
        "filter": {"max_adjacent_depth_jump_m": args.depth_jump, "min_points": args.min_points,
                   "component": "largest four-connected continuous-depth surface"},
        "clouds": len(results), "skipped": len(skipped),
        "clouds_by_class": dict(Counter(row["class"] for row in results)),
        "points": sum(row["points"] for row in results),
        "max_reprojection_error_px": maximum_reprojection_error,
    }
    for name, payload in (("summary.json", summary), ("observations.json", {"clouds": results, "skipped": skipped})):
        (args.output / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
