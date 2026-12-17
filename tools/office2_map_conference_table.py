"""Associate conference-table observations and render the office2 room map."""
import argparse
from itertools import product
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree

from office2_extract_objects_3d import save_ply, WORKSPACE

RESULTS = WORKSPACE / "pointcloud_results"
OBSERVATIONS = RESULTS / "office2_object_clouds"
REPLICA = WORKSPACE / "external/OVO/data/input/Datasets/Replica"
SEEDS = {(225, 6), (375, 6)}
MATCH_RADIUS = 0.05
MIN_OVERLAP = 0.80
VOXEL = 0.02
MIN_FRAMES = 2
BOX_RGB = np.array([255, 131, 20], dtype=np.uint8)
TABLE_RGB = np.array([21, 148, 210], dtype=np.uint8)


def read_ply_vertices(path):
    vertex = PlyData.read(path)["vertex"].data
    points = np.column_stack([vertex[key] for key in ("x", "y", "z")])
    colors = np.column_stack([vertex[key] for key in ("red", "green", "blue")])
    return points, colors


def voxel_average(points, colors, frame_ids):
    keys, inverse = np.unique(np.floor(points / VOXEL).astype(np.int32),
                              axis=0, return_inverse=True)
    hits = np.bincount(inverse, minlength=len(keys))
    pairs = np.unique(np.column_stack((inverse, frame_ids)), axis=0)
    support = np.bincount(pairs[:, 0], minlength=len(keys))
    keep = support >= MIN_FRAMES

    def average(values):
        return np.column_stack([
            np.bincount(inverse, weights=column, minlength=len(keys)) / hits
            for column in values.T
        ])[keep]

    return average(points), np.rint(average(colors)).astype(np.uint8), support[keep]


def box_geometry(lower, upper):
    bits = np.array(list(product((0, 1), repeat=3)))
    corners = np.where(bits, upper, lower)
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8)
             if np.count_nonzero(bits[i] != bits[j]) == 1]
    return corners, edges


def render(path, room, room_rgb, points, corners, edges, center, camera, poses):
    figure, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    figure.suptitle("Replica office2 | table_001 (conference table)", fontsize=17)

    ax = axes[0, 0]
    # Remove the ceiling visually in the bird's-eye map.
    cut = np.flatnonzero(room[:, 2] < 0.45)[::5]
    cut = cut[np.argsort(room[cut, 2])]
    ax.scatter(*room[cut, :2].T, c=room_rgb[cut] / 255, s=0.45)
    ax.scatter(*points[:, :2].T, color=TABLE_RGB / 255, s=2)
    for i, j in edges:
        ax.plot(*corners[[i, j], :2].T, color=BOX_RGB / 255, linewidth=2)
    ax.scatter(*center[:2], color="#202939", marker="+", s=85, zorder=10)
    ax.annotate(f"table_001\n({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f}) m",
                center[:2], xytext=(32, -28), textcoords="offset points",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#e78736"),
                arrowprops=dict(arrowstyle="-", color="#e78736"), zorder=11)
    ax.set(title="Room map | top view", xlabel="World X (m)", ylabel="World Y (m)")
    ax.set_aspect("equal")

    ax = axes[0, 1]
    ax.remove()
    ax = figure.add_subplot(222, projection="3d")
    neighborhood = np.all(np.abs(room[:, :2] - center[:2]) < (1.5, 1.25), axis=1)
    near = np.flatnonzero(neighborhood & (room[:, 2] < 0.15))[::8]
    ax.scatter(*room[near].T, color="#b4bac3", alpha=0.25, s=0.45, depthshade=False)
    ax.scatter(*points.T, color=TABLE_RGB / 255, s=2.3, depthshade=False)
    for i, j in edges:
        ax.plot(*corners[[i, j]].T, color=BOX_RGB / 255, linewidth=2)
    ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)",
           title="3D box | observed table surface")
    ax.set_box_aspect(np.ptp(room[near], axis=0))
    ax.view_init(elev=38, azim=-45)

    for ax, frame in zip(axes[1], sorted(frame for frame, _ in SEEDS)):
        rgb_path = REPLICA / "office2/results" / f"frame{frame:06d}.jpg"
        rgb = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)
        pose = poses[frame]
        local = (corners - pose[:3, 3]) @ pose[:3, :3]
        if np.any(local[:, 2] <= 0):
            raise ValueError(f"Box crosses the camera plane in frame {frame}")
        uv = local[:, :2] / local[:, 2, None]
        uv = uv * [camera["fx"], camera["fy"]] + [camera["cx"], camera["cy"]]
        ax.imshow(rgb)
        for i, j in edges:
            ax.plot(*uv[[i, j]].T, color=BOX_RGB / 255, linewidth=1.4)
        ax.set(xlim=(0, rgb.shape[1]), ylim=(rgb.shape[0], 0),
               title=f"3D box projected into frame {frame:06d}")
        ax.axis("off")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    payload = json.loads((OBSERVATIONS / "observations.json").read_text())
    camera = json.loads((OBSERVATIONS / "summary.json").read_text())["camera"]
    candidates = [row for row in payload["clouds"] if row["class"] == "dining table"]
    seeds = [read_ply_vertices(OBSERVATIONS / row["ply"])[0] for row in candidates
             if (row["frame_id"], row["instance_in_frame"]) in SEEDS]
    if len(seeds) != len(SEEDS):
        raise ValueError("Conference table anchor observations are missing")
    reference = cKDTree(np.concatenate(seeds))
    accepted, rejected, points, colors, frame_ids = [], [], [], [], []
    for row in candidates:
        xyz, rgb = read_ply_vertices(OBSERVATIONS / row["ply"])
        distances, _ = reference.query(xyz, distance_upper_bound=MATCH_RADIUS)
        near = np.isfinite(distances)
        ratio = float(near.mean())
        record = {"frame_id": row["frame_id"], "instance_in_frame": row["instance_in_frame"],
                  "confidence": row["confidence"], "overlap": ratio, "source_ply": row["ply"]}
        if ratio < MIN_OVERLAP:
            rejected.append(record)
            continue
        accepted.append(record)
        points.append(xyz[near])
        colors.append(rgb[near])
        frame_ids.append(np.full(near.sum(), row["frame_id"], dtype=np.int32))

    fused, rgb, support = voxel_average(np.concatenate(points), np.concatenate(colors),
                                        np.concatenate(frame_ids))
    if not len(fused):
        raise ValueError("No points received multi-frame support")
    lower, upper = fused.min(axis=0), fused.max(axis=0)
    center = (lower + upper) / 2
    corners, edges = box_geometry(lower, upper)
    wire = np.concatenate([
        np.linspace(corners[i], corners[j],
                    max(2, int(np.ceil(np.linalg.norm(corners[i] - corners[j]) / 0.004)) + 1))
        for i, j in edges
    ])
    room, room_rgb = read_ply_vertices(REPLICA / "office2_mesh.ply")
    dim_rgb = np.rint(room_rgb * 0.53 + 96).astype(np.uint8)
    save_ply(args.output / "table_001.ply", fused, rgb)
    save_ply(args.output / "table_001_box.ply", wire, np.broadcast_to(BOX_RGB, wire.shape))
    save_ply(args.output / "room_with_table_001.ply", np.concatenate((room, fused, wire)),
             np.concatenate((dim_rgb, np.broadcast_to(TABLE_RGB, fused.shape),
                             np.broadcast_to(BOX_RGB, wire.shape))))
    poses = np.loadtxt(REPLICA / "office2/traj.txt").reshape(-1, 4, 4)
    render(args.output / "room_preview.png", room, room_rgb, fused, corners, edges,
           center, camera, poses)

    metadata = {
        "object_id": "table_001", "name": "会议桌", "source_class": "dining table",
        "coordinate_system": "Replica office2 world", "units": "m",
        "center_xyz": center.tolist(), "bbox_min_xyz": lower.tolist(),
        "bbox_max_xyz": upper.tolist(), "size_xyz": (upper - lower).tolist(),
        "point_count": len(fused), "position_definition": "observed AABB center",
        "seed_frames": sorted(frame for frame, _ in SEEDS),
        "source_frames": sorted({row["frame_id"] for row in accepted}),
        "accepted_observations": accepted, "rejected_observations": rejected,
        "match_radius_m": MATCH_RADIUS, "minimum_overlap": MIN_OVERLAP,
        "voxel_size_m": VOXEL, "minimum_distinct_frames_per_voxel": MIN_FRAMES,
        "median_distinct_frames_per_voxel": float(np.median(support)),
    }
    (args.output / "table_001.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(accepted)} observations, {len(metadata['source_frames'])} frames, "
          f"{len(rejected)} rejected, {len(fused)} points")
    print("Center:", center, "Size:", upper - lower)


if __name__ == "__main__":
    main()
