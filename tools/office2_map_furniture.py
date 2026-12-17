"""Fuse reviewed chair and sofa observations into the office2 table map."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from office2_map_conference_table import (
    OBSERVATIONS, REPLICA, RESULTS, box_geometry, read_ply_vertices, save_ply,
    voxel_average,
)


# Each anchor is (frame ID, per-frame instance index). Multiple anchors
# link components that were verified against the source RGB views.
INSTANCE_ANCHORS = {
    "chair_001": ((225, 0),),
    "chair_002": ((450, 0),),
    "chair_003": ((0, 2), (250, 4)),
    "chair_004": ((225, 1), (1525, 1)),
    "chair_005": ((375, 0),),
    "sofa_001": ((600, 0), (800, 0)),
}
REVIEWED_REJECTIONS = {
    (150, 4): "bin",
    (275, 6): "stool",
    (1425, 1): "side table",
}
COLORS = {
    "table_001": "#168bcc", "chair_001": "#de3b33", "chair_002": "#a83abe",
    "chair_003": "#25803f", "chair_004": "#d17300", "chair_005": "#006f75",
    "sofa_001": "#4e4cca",
}
MATCH_RADIUS = 0.045
HIGH_OVERLAP = 0.66
LOW_OVERLAP = 0.20
MATCH_VOXEL = 0.025


def identity(row):
    return row["frame_id"], row["instance_in_frame"]


def color_for(object_id):
    token = COLORS[object_id].lstrip("#")
    return np.array([int(token[pos:pos + 2], 16) for pos in (0, 2, 4)], dtype=np.uint8)


def associate(rows, clouds):
    samples = []
    for row in rows:
        points = clouds[row["ply"]][0]
        _, indices = np.unique(np.floor(points / MATCH_VOXEL).astype(np.int32),
                               axis=0, return_index=True)
        samples.append(points[indices])
    trees = [cKDTree(points) for points in samples]
    overlap = np.eye(len(rows))
    for i, points in enumerate(samples):
        for j, tree in enumerate(trees):
            if i != j:
                distances, _ = tree.query(points, distance_upper_bound=MATCH_RADIUS)
                overlap[i, j] = np.isfinite(distances).mean()
    adjacency = (np.maximum(overlap, overlap.T) >= HIGH_OVERLAP)
    adjacency &= np.minimum(overlap, overlap.T) >= LOW_OVERLAP
    _, labels = connected_components(adjacency, directed=False)
    return {identity(row): int(label) for row, label in zip(rows, labels)}


def save_preview(path, room, colors, objects, instances):
    figure = plt.figure(figsize=(13, 8), layout="constrained")
    top = figure.add_subplot(121)
    oblique = figure.add_subplot(122, projection="3d")
    visible = np.flatnonzero(room[:, 2] < 0.4)[::4]
    visible = visible[np.argsort(room[visible, 2])]
    washed = (colors[visible] / 255) * 0.35 + 0.61
    top.scatter(*room[visible, :2].T, s=0.55, c=washed)
    oblique.scatter(*room[visible[::3]].T, s=0.5, c="#c4c9cf", alpha=0.22,
                    depthshade=False)
    offsets = {
        "table_001": (50, 20), "chair_001": (-78, -14), "chair_002": (48, 45),
        "chair_003": (-90, 5), "chair_004": (56, -35), "chair_005": (-85, 8),
        "sofa_001": (65, -17),
    }
    for obj in objects:
        uid = obj["object_id"]
        color = COLORS[uid]
        points = instances[uid][0]
        corners, edges = box_geometry(np.array(obj["bbox_min_xyz"]),
                                      np.array(obj["bbox_max_xyz"]))
        top.scatter(*points[:, :2].T, s=1.4, c=color, alpha=0.60)
        oblique.scatter(*points[::2].T, s=2, c=color, alpha=0.8, depthshade=False)
        for i, j in edges:
            top.plot(*corners[[i, j], :2].T, c=color, lw=1.2, zorder=4)
            oblique.plot(*corners[[i, j]].T, c=color, lw=1.2)
        center = np.asarray(obj["center_xyz"])
        top.annotate(f"{uid}\n({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f})",
                     center[:2], xytext=offsets[uid], textcoords="offset points",
                     fontsize=8, color=color, zorder=10,
                     bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=color),
                     arrowprops=dict(arrowstyle="-", color=color, lw=0.8))
    top.set(xlabel="World X (m)", ylabel="World Y (m)", title="Top view | AABB centers in meters")
    top.set_aspect("equal")
    top.margins(x=0.24, y=0.09)
    oblique.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title="3D view | fused surfaces and boxes")
    oblique.set_box_aspect((*np.ptp(room[:, :2], axis=0), 2.5))
    oblique.set_zticks([-1.2, -0.8, -0.4, 0.0, 0.4])
    oblique.view_init(elev=56, azim=-55)
    figure.suptitle("Replica office2 | conference table, chairs and sectional sofa", fontsize=16)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    table_dir = RESULTS / "office2_table_001"
    table = json.loads((table_dir / "table_001.json").read_text())
    rows = json.loads((OBSERVATIONS / "observations.json").read_text())["clouds"]
    objects, rejected = [table], []
    instances = {"table_001": read_ply_vertices(table_dir / "table_001.ply")}
    tabletop = cKDTree(instances["table_001"][0])
    room, room_rgb = read_ply_vertices(REPLICA / "office2_mesh.ply")
    floor_cut = float(np.quantile(room[:, 2], 0.02) + 0.02)
    for category, prefix in (("chair", "chair_"), ("couch", "sofa_")):
        candidates = [row for row in rows if row["class"] == category]
        clouds = {row["ply"]: read_ply_vertices(OBSERVATIONS / row["ply"]) for row in candidates}
        labels = associate(candidates, clouds)
        assignments = {}
        for uid, anchors in INSTANCE_ANCHORS.items():
            if not uid.startswith(prefix):
                continue
            for anchor in anchors:
                label = labels[anchor]
                if assignments.setdefault(label, uid) != uid:
                    raise ValueError(f"Conflicting reviewed furniture components for {uid}")
        discarded = ({labels[key]: value for key, value in REVIEWED_REJECTIONS.items()}
                     if category == "chair" else {})
        if assigned_labels := set(discarded) & set(assignments):
            raise ValueError(f"Retained and rejected components overlap: {assigned_labels}")
        for uid in sorted(set(assignments.values())):
            members = [row for row in candidates if assignments.get(labels[identity(row)]) == uid]
            xyz, rgb, frames = [], [], []
            for row in members:
                points, colors = clouds[row["ply"]]
                xyz.append(points)
                rgb.append(colors)
                frames.append(np.full(len(points), row["frame_id"], dtype=np.int32))
            points, colors, _ = voxel_average(np.concatenate(xyz), np.concatenate(rgb),
                                               np.concatenate(frames))
            if category == "chair":
                distances, _ = tabletop.query(points)
                keep = (distances > 0.03) & (points[:, 2] > floor_cut)
                points, colors = points[keep], colors[keep]
            if not len(points):
                raise ValueError(f"No multi-frame voxels for {uid}")
            low, high = points.min(axis=0), points.max(axis=0)
            objects.append({
                "object_id": uid, "name": "椅子" if category == "chair" else "转角沙发",
                "source_class": category, "center_xyz": ((low + high) / 2).tolist(),
                "bbox_min_xyz": low.tolist(), "bbox_max_xyz": high.tolist(),
                "size_xyz": (high - low).tolist(), "point_count": len(points),
                "source_frames": sorted({row["frame_id"] for row in members}),
                "accepted_observations": [
                    {"frame_id": row["frame_id"], "instance_in_frame": row["instance_in_frame"],
                     "source_ply": row["ply"], "confidence": row["confidence"]}
                    for row in members
                ],
                "reviewed_component_anchors": INSTANCE_ANCHORS[uid],
            })
            instances[uid] = points, colors
        for row in candidates:
            label = labels[identity(row)]
            if label not in assignments:
                rejected.append({"frame_id": row["frame_id"], "source_ply": row["ply"],
                                 "reason": discarded.get(label, "unreviewed component")})

    scene_points = [room]
    scene_colors = [np.rint(room_rgb * 0.45 + 117).astype(np.uint8)]
    out_clouds = args.output / "objects"
    out_clouds.mkdir()
    csv_rows = []
    for obj in objects:
        uid = obj["object_id"]
        points, rgb = instances[uid]
        color = color_for(uid)
        obj["display_color"] = COLORS[uid]
        obj["ply"] = f"objects/{uid}.ply"
        save_ply(args.output / obj["ply"], points, rgb)
        corners, edges = box_geometry(np.array(obj["bbox_min_xyz"]),
                                      np.array(obj["bbox_max_xyz"]))
        wire = np.concatenate([
            np.linspace(corners[i], corners[j],
                        int(np.ceil(np.linalg.norm(corners[i] - corners[j]) / 0.004)) + 2)
            for i, j in edges
        ])
        scene_points.extend([points, wire])
        scene_colors.extend([np.broadcast_to(color, points.shape), np.broadcast_to(color, wire.shape)])
        csv_rows.append([uid, obj["name"], *obj["center_xyz"], *obj["size_xyz"],
                         len(obj["source_frames"]), len(obj["accepted_observations"]), len(points)])
    save_ply(args.output / "room_furniture_map.ply", np.concatenate(scene_points),
             np.concatenate(scene_colors))
    save_preview(args.output / "room_preview.png", room, room_rgb, objects, instances)
    with (args.output / "objects.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["object_id", "name", "x_m", "y_m", "z_m", "size_x_m", "size_y_m",
                         "size_z_m", "frames", "observations", "points"])
        writer.writerows(csv_rows)
    (args.output / "objects.json").write_text(json.dumps({
        "coordinate_system": "Replica office2 world", "units": "m",
        "position_definition": "observed AABB center",
        "association": {"sample_voxel_m": MATCH_VOXEL, "match_radius_m": MATCH_RADIUS,
                        "strong_overlap": HIGH_OVERLAP, "weak_overlap": LOW_OVERLAP,
                        "review": "RGB source views and spatial proximity used to link or reject components"},
        "chair_cleanup": {"minimum_tabletop_distance_m": 0.03, "minimum_world_z_m": floor_cut},
        "objects": objects, "excluded_chair_or_sofa_observations": rejected,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    for row in csv_rows:
        print(row[0], np.round(row[2:5], 3), np.round(row[5:8], 3), row[8:])
    print("Excluded observations:", len(rejected))


if __name__ == "__main__":
    main()
