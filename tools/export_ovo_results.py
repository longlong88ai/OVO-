"""Export OVO checkpoint points, optional reference mesh labels, and text queries.

Only load checkpoints produced by a trusted local OVO run.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plyfile import PlyData, PlyElement
import yaml
from prepare_assets import configure_hf_environment

ROOT = Path(__file__).resolve().parents[1]
OVO = ROOT / "external/OVO"


def array(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def write_ply(path, xyz, rgb, field_name, values):
    vertices = np.empty(len(xyz), dtype=[
        ("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"),
        ("blue", "u1"), (field_name, "i4")])
    for i, key in enumerate(("x", "y", "z")):
        vertices[key] = xyz[:, i]
    for i, key in enumerate(("red", "green", "blue")):
        vertices[key] = rgb[:, i]
    vertices[field_name] = values
    PlyData([PlyElement.describe(vertices,"vertex")],text=False,byte_order="<").write(path)


def preview(path, xyz, colors, title):
    n = min(len(xyz), 150000)
    index = np.random.default_rng(42).choice(len(xyz), n, replace=False)
    fig = plt.figure(figsize=(9,6),layout="constrained")
    ax = fig.add_subplot(111,projection="3d")
    ax.scatter(*xyz[index].T,c=colors[index]/255,s=.4,depthshade=False)
    ax.set_box_aspect(np.maximum(np.ptp(xyz,axis=0),.05))
    ax.set(xlabel="X (m)",ylabel="Y (m)",zlabel="Z (m)",title=title)
    ax.view_init(elev=26,azim=-55)
    fig.savefig(path,dpi=155)
    plt.close(fig)


def export_mesh(mesh_path, labels_path, output, classes):
    vertex = PlyData.read(mesh_path)["vertex"].data
    xyz = np.column_stack([vertex[key] for key in ("x","y","z")])
    labels = np.loadtxt(labels_path,dtype=np.int32).reshape(-1)
    if len(labels) != len(xyz) or np.any(labels >= len(classes)):
        raise ValueError("Reference mesh and official segmentation labels are incompatible")
    palette = np.rint(plt.get_cmap("tab20")(np.arange(len(classes)) % 20)[:,:3]*255).astype(np.uint8)
    colors = np.full(xyz.shape,140,dtype=np.uint8)
    valid = labels>=0
    colors[valid] = palette[labels[valid]]
    write_ply(output/"semantic_mesh_colored.ply",xyz,colors,"class_id",labels)
    preview(output/"semantic_mesh_preview.png",xyz,colors,"OVO predicted labels on reference mesh")
    counts = {name:int(np.count_nonzero(labels==i)) for i,name in enumerate(classes)}
    (output/"semantic_summary.json").write_text(json.dumps({
        "mesh_vertices":len(xyz),"class_counts":counts,
        "class_id_reference":"class_names_reduced in Replica eval_info.yaml",
        "note":"Official OVO predictions projected to reference mesh; not an independently reconstructed mesh.",
    },indent=2),encoding="utf-8")


def export_checkpoint(args, output):
    configure_hf_environment(os.environ)
    import torch
    # OVO uses configuration-relative paths and upstream models, so use its root.
    ovo_root = args.ovo_root.resolve()
    sys.path[:0] = [str(ovo_root),str(ovo_root/"thirdParty/segment-anything-2"),
                    str(ovo_root/"thirdParty/perception_models")]
    os.chdir(ovo_root)
    checkpoint = torch.load(args.scene_dir/"ovo_map.ckpt",map_location="cpu")
    params=checkpoint.get("map_params")
    if params is None:
        params=checkpoint["gaussian_params"]
    xyz=array(params["xyz"]).reshape(-1,3)
    ids=array(params["obj_ids"]).reshape(-1).astype(np.int32)
    if len(ids)!=len(xyz):
        raise ValueError("Inconsistent map point and object ID counts")
    if params.get("color") is not None:
        rgb = array(params["color"]).reshape(-1,3)
        if np.max(rgb)<=1.01: rgb=rgb*255
    elif params.get("features_dc") is not None:
        rgb=(array(params["features_dc"]).reshape(-1,3)*.28209479177387814+.5)*255
    else:
        rgb=np.full_like(xyz,160)
    rgb=np.clip(np.rint(rgb),0,255).astype(np.uint8)
    write_ply(output/"map_colored.ply",xyz,rgb,"object_id",ids)
    preview(output/"map_preview.png",xyz,rgb,"OVO reconstructed point map")
    if args.queries:
        del checkpoint, params
        from run_eval import load_representation
        representation,_=load_representation(args.scene_dir,eval=True)
        object_ids=np.array(list(representation.objects.keys()),dtype=np.int32)
        similarity=array(representation.query(args.queries))
        if similarity.shape!=(len(object_ids),len(args.queries)):
            raise ValueError(f"Unexpected query output shape {similarity.shape}")
        result={}
        for j,query in enumerate(args.queries):
            entries=[]
            for index in np.argsort(-similarity[:,j]):
                object_id=object_ids[index]
                p=xyz[ids==object_id]
                if not len(p):
                    continue
                entries.append({"object_id":int(object_id),"score":float(similarity[index,j]),
                                "map_points":len(p),"centroid_xyz":p.mean(0).tolist()})
                if len(entries)>=args.top_k: break
            result[query]=entries
        (output/"text_queries.json").write_text(json.dumps({"queries":args.queries,"results":result,
            "note":"Vision-language similarity scores are not calibrated probabilities."},indent=2),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ovo-root",type=Path,default=OVO)
    parser.add_argument("--scene-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mesh",type=Path)
    parser.add_argument("--labels",type=Path)
    parser.add_argument("--queries",nargs="+")
    parser.add_argument("--top-k",type=int,default=3)
    parser.add_argument("--mesh-only",action="store_true")
    args=parser.parse_args()
    args.scene_dir=args.scene_dir.resolve()
    args.output=args.output.resolve()
    if bool(args.mesh)!=bool(args.labels) or (args.mesh_only and args.mesh is None):
        parser.error("Supply --mesh and --labels together, required with --mesh-only")
    args.output.mkdir(parents=True,exist_ok=False)
    if args.mesh:
        config=yaml.safe_load((args.ovo_root/"data/working/configs/Replica/eval_info.yaml").read_text())
        export_mesh(args.mesh.resolve(),args.labels.resolve(),args.output,config["class_names_reduced"])
    if not args.mesh_only:
        export_checkpoint(args,args.output)


if __name__=="__main__":
    main()
