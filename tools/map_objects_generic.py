"""Automatically associate objects from a calibrated RGB-D sequence.

Unlike the reviewed office2 map, this general workflow does not rely on
hard-coded reference frames. Outputs are object candidates requiring review.
"""
import argparse
from collections import Counter
import csv
import colorsys
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from office2_extract_objects_3d import save_ply
from office2_map_conference_table import box_geometry, read_ply_vertices, voxel_average
from office2_map_furniture import associate, identity, MATCH_RADIUS, MATCH_VOXEL, HIGH_OVERLAP, LOW_OVERLAP

PREFIX = {"chair":"chair", "dining table":"table", "couch":"sofa"}
NAMES = {"chair":"椅子", "dining table":"桌子", "couch":"沙发"}


def instance_color(index):
    return np.rint(np.array(colorsys.hsv_to_rgb((index*.61803398875)%1,.76,.90))*255).astype(np.uint8)


def fuse_members(members, clouds):
    xyz, rgb, frame_ids = [], [], []
    for row in members:
        points, colors = clouds[row["ply"]]
        xyz.append(points)
        rgb.append(colors)
        frame_ids.append(np.full(len(points), row["frame_id"], dtype=np.int32))
    points, colors, _ = voxel_average(np.concatenate(xyz), np.concatenate(rgb), np.concatenate(frame_ids))
    return points, colors


def merge_contained_components(components, clouds):
    """Consolidate strongly overlapping same-class fragments after fusion."""
    merged_count = 0
    while True:
        components.sort(key=lambda c: -len(c["points"]))
        match = None
        for i, larger in enumerate(components):
            tree = cKDTree(larger["points"])
            for j in range(i + 1, len(components)):
                smaller = components[j]
                if np.mean(tree.query(smaller["points"])[0] <= .05) >= .90:
                    match = i, j
                    break
            if match is not None:
                break
        if match is None:
            return components, merged_count
        i, j = match
        members = components[i]["members"] + components[j]["members"]
        points, colors = fuse_members(members, clouds)
        components[i] = {"members":members,"points":points,"colors":colors}
        components.pop(j)
        merged_count += 1


def render(output, room, room_rgb, objects, clouds):
    fig = plt.figure(figsize=(12, 7), layout="constrained")
    top = fig.add_subplot(121)
    oblique = fig.add_subplot(122, projection="3d")
    if room is not None:
        select = np.flatnonzero(room[:,2]<np.quantile(room[:,2],.70))[::5]
        select = select[np.argsort(room[select,2])]
        color = room_rgb[select]/255*.38+.6
        top.scatter(*room[select,:2].T,c=color,s=.45)
        oblique.scatter(*room[select[::3]].T,c="#b8bec7",s=.4,alpha=.25,depthshade=False)
    for item in objects:
        uid=item["object_id"]
        points=clouds[uid][0]
        color=np.array(item["rgb"])/255
        top.scatter(*points[:,:2].T,s=2,c=color[None,:])
        oblique.scatter(*points[::2].T,s=2,c=color[None,:],depthshade=False)
        corners,edges=box_geometry(np.array(item["bbox_min_xyz"]),np.array(item["bbox_max_xyz"]))
        for i,j in edges:
            top.plot(*corners[[i,j],:2].T,c=color,lw=1)
            oblique.plot(*corners[[i,j]].T,c=color,lw=1)
        if len(objects)<=18:
            top.annotate(uid,item["center_xyz"][:2],fontsize=8,color=color,
                         bbox=dict(fc="white",ec=color,alpha=.8,pad=1))
    top.set(title="World XY | object candidates",xlabel="X (m)",ylabel="Y (m)",aspect="equal")
    oblique.set(title="Fused candidate geometry and AABBs",xlabel="X (m)",ylabel="Y (m)",zlabel="Z (m)")
    bounds=room if room is not None else np.concatenate([p for p,_ in clouds.values()])
    oblique.set_box_aspect(np.maximum(np.ptp(bounds,axis=0),.1))
    oblique.view_init(elev=49,azim=-52)
    fig.suptitle(f"Automatically associated RGB-D object candidates | {len(objects)} instances")
    fig.savefig(output,dpi=155)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations",required=True,type=Path,help="observations.json produced by RGB-D extraction")
    parser.add_argument("--mesh",type=Path,help="Optional reference/background RGB PLY in the same world coordinates")
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--min-views",type=int,default=2)
    args=parser.parse_args()
    if args.min_views<2:
        parser.error("--min-views must be at least 2 for multi-frame fusion")
    base=args.observations.parent
    metadata=json.loads((base/"summary.json").read_text())
    rows=json.loads(args.observations.read_text())["clouds"]
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"objects").mkdir()
    objects, skipped, fused_clouds=[],[],{}
    contained_merges=0
    for category in PREFIX:
        items=[row for row in rows if row["class"]==category]
        if not items:
            continue
        clouds={row["ply"]:read_ply_vertices(base/row["ply"]) for row in items}
        groups=associate(items,clouds)
        counter=0
        components=[]
        for group in sorted(set(groups.values())):
            members=[row for row in items if groups[identity(row)]==group]
            frames=sorted({row["frame_id"] for row in members})
            if len(frames)<args.min_views:
                skipped.append({"class":category,"reason":"insufficient distinct views",
                                "source_ply":[r["ply"] for r in members],"frames":frames})
                continue
            points,colors=fuse_members(members,clouds)
            if len(points)<20:
                skipped.append({"class":category,"reason":"insufficient shared multi-frame voxels",
                                "source_ply":[r["ply"] for r in members],"frames":frames})
                continue
            components.append({"members":members,"points":points,"colors":colors})
        components,count=merge_contained_components(components,clouds)
        contained_merges+=count
        for component in components:
            members=component["members"]
            points,colors=component["points"],component["colors"]
            frames=sorted({row["frame_id"] for row in members})
            counter+=1
            uid=f"{PREFIX[category]}_{counter:03d}"
            lo,hi=points.min(0),points.max(0)
            color=instance_color(len(objects))
            record={"object_id":uid,"name":NAMES[category],"source_class":category,
                    "center_xyz":((lo+hi)/2).tolist(),"bbox_min_xyz":lo.tolist(),
                    "bbox_max_xyz":hi.tolist(),"size_xyz":(hi-lo).tolist(),"point_count":len(points),
                    "source_frames":frames,"source_observations":len(members),"rgb":color.tolist(),
                    "display_color":"#%02x%02x%02x"%tuple(color),
                    "ply":f"objects/{uid}.ply","status":"automatic_candidate_requires_review"}
            objects.append(record)
            fused_clouds[uid]=points,colors
    coordinate=metadata["coordinate_system"].removesuffix(", meters")
    room,room_rgb=None,None
    scene_points,scene_rgb=[],[]
    if args.mesh:
        room,room_rgb=read_ply_vertices(args.mesh)
        scene_points.append(room)
        scene_rgb.append(np.rint(room_rgb*.45+117).astype(np.uint8))
    for obj in objects:
        uid=obj["object_id"]
        points,rgb=fused_clouds[uid]
        color=np.array(obj["rgb"],dtype=np.uint8)
        save_ply(args.output/obj["ply"],points,rgb,coordinate)
        corners,edges=box_geometry(np.array(obj["bbox_min_xyz"]),np.array(obj["bbox_max_xyz"]))
        wire=np.concatenate([np.linspace(corners[i],corners[j],
                    max(2,int(np.ceil(np.linalg.norm(corners[i]-corners[j])/.004))+1))
                    for i,j in edges])
        scene_points.extend((points,wire))
        scene_rgb.extend((np.broadcast_to(color,points.shape),np.broadcast_to(color,wire.shape)))
    if scene_points:
        save_ply(args.output/"room_furniture_map.ply",np.concatenate(scene_points),
                 np.concatenate(scene_rgb),coordinate)
    if objects:
        render(args.output/"room_preview.png",room,room_rgb,objects,fused_clouds)
    payload={"coordinate_system":coordinate,"units":"m","position_definition":"observed AABB center",
             "association":{"radius_m":MATCH_RADIUS,"sampling_voxel_m":MATCH_VOXEL,
                            "strong_overlap":HIGH_OVERLAP,"weak_overlap":LOW_OVERLAP,
                            "min_views":args.min_views,"fusion_voxel_m":.02,
                            "post_fusion_containment_distance_m":.05,"post_fusion_containment_fraction":.90,
                            "contained_merges":contained_merges},
             "objects":objects,"unresolved_groups":skipped,
             "notice":"Automatic candidate groups can contain duplicate/merged or misclassified objects; manually review before deployment."}
    (args.output/"objects.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding="utf-8")
    with (args.output/"objects.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.writer(stream)
        writer.writerow(["object_id","name","x_m","y_m","z_m","size_x_m","size_y_m","size_z_m",
                         "points","source_frames","source_observations"])
        for obj in objects:
            writer.writerow([obj["object_id"],obj["name"],*obj["center_xyz"],*obj["size_xyz"],
                             obj["point_count"],len(obj["source_frames"]),obj["source_observations"]])
    print(json.dumps({"candidate_count":len(objects),"counts_by_class":dict(Counter(o["source_class"] for o in objects)),
                      "unresolved_groups":len(skipped),"contained_merges":contained_merges},indent=2),flush=True)


if __name__=="__main__":
    main()
