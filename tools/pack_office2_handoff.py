"""Validate and bundle the static furniture-map outputs without including source data."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np
from plyfile import PlyData

ROOT=Path(__file__).resolve().parents[1]


def xyz_rgb(path):
    v=PlyData.read(path)["vertex"].data
    xyz=np.column_stack([v[k] for k in ("x","y","z")])
    rgb=np.column_stack([v[k] for k in ("red","green","blue")])
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError(f"Invalid cloud: {path}")
    return xyz,rgb


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"pointcloud_results/office2_furniture_map")
    parser.add_argument("--output",type=Path,required=True,help="Path to new zip file")
    args=parser.parse_args()
    src=args.source.resolve()
    args.output=args.output.resolve()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        folder=Path(tmp)/args.output.stem
        (folder/"objects").mkdir(parents=True)
        for name in ("room_furniture_map.ply","objects.json","objects.csv","room_preview.png"):
            shutil.copy2(src/name,folder/name)
        scene,scene_rgb=xyz_rgb(folder/"room_furniture_map.ply")
        metadata=json.loads((folder/"objects.json").read_text())
        assert metadata["coordinate_system"]=="Replica office2 world" and metadata["units"]=="m"
        seen=set()
        for obj in metadata["objects"]:
            uid=obj["object_id"]
            target=Path("objects")/f"{uid}.ply"
            assert Path(obj["ply"])==target and uid not in seen
            seen.add(uid)
            shutil.copy2(src/target,folder/target)
            points,_=xyz_rgb(folder/target)
            lo,hi=points.min(0),points.max(0)
            assert len(points)==obj["point_count"]
            assert np.allclose(lo,obj["bbox_min_xyz"]) and np.allclose(hi,obj["bbox_max_xyz"])
            assert np.allclose((lo+hi)/2,obj["center_xyz"]) and np.allclose(hi-lo,obj["size_xyz"])
            token=obj["display_color"].lstrip("#")
            color=np.array([int(token[j:j+2],16) for j in (0,2,4)])
            layer=scene[np.all(scene_rgb==color,axis=1)]
            assert len(layer)>len(points) and np.allclose(layer[:len(points)],points)
            assert np.allclose(layer.min(0),lo) and np.allclose(layer.max(0),hi)
        (folder/"README.md").write_text(
            "# office2 静态物品地图\n\n坐标使用 Replica office2 世界坐标，单位为米。"
            "打开 room_furniture_map.ply 查看整体点云及边框；objects.json 提供独立 PLY 相对路径、"
            "物品名称、中心坐标、AABB 与显示颜色。AABB 仅根据可见表面估计。"
            "目标地图坐标不一致时，应统一变换点云、中心和所有包围盒角点。"
            "历史来源帧 PLY 只用于追溯，包内不包含原始采集数据。\n",encoding="utf-8")
        checksums=[]
        for file in sorted(folder.rglob("*")):
            if file.is_file():
                checksums.append(f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {file.relative_to(folder)}")
        (folder/"SHA256SUMS").write_text("\n".join(checksums)+"\n",encoding="utf-8")
        temporary=Path(tmp)/"handoff.zip"
        with zipfile.ZipFile(temporary,"w",compression=zipfile.ZIP_DEFLATED) as out:
            for file in sorted(folder.rglob("*")):
                if file.is_file():
                    out.write(file,file.relative_to(folder.parent))
        with zipfile.ZipFile(temporary) as archive:
            assert archive.testzip() is None
        temporary.rename(args.output)
        print(f"Validated {len(seen)} objects, {len(scene)} scene points, {len(checksums)} file hashes.")


if __name__=="__main__":
    main()
