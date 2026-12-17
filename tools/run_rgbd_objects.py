"""Run three stages on any Replica-style RGB-D sequence with calibrated poses."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir",required=True,type=Path,
                        help="Directory containing results/frameNNNNNN.jpg, depthNNNNNN.png, traj.txt")
    parser.add_argument("--camera-config",type=Path,default=ROOT/"configs/office2_camera.yaml")
    parser.add_argument("--mesh",type=Path,help="Optional room PLY in the same world coordinates")
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--weights",type=Path,default=ROOT/"models/yolo11n-seg.pt")
    parser.add_argument("--stride",type=int,default=25)
    parser.add_argument("--confidence",type=float,default=.35)
    parser.add_argument("--coordinate-system",help="World frame name (default: scene directory name)")
    args=parser.parse_args()
    scene=args.scene_dir.resolve()
    output=args.output.resolve()
    if not (scene/"traj.txt").is_file() or not (scene/"results").is_dir():
        raise FileNotFoundError(f"Missing calibrated RGB-D sequence: {scene}")
    output.mkdir(parents=True,exist_ok=False)
    coord=args.coordinate_system or f"{scene.name} world"
    commands=[
        ["office2_segment_2d.py","--images",str(scene/"results"),"--weights",str(args.weights.resolve()),
         "--stride",str(args.stride),"--confidence",str(args.confidence),"--output",str(output/"instance_2d")],
        ["office2_extract_objects_3d.py","--instances",str(output/"instance_2d/instances.json"),
         "--camera-config",str(args.camera_config.resolve()),"--coordinate-system",coord,
         "--output",str(output/"object_clouds")],
        ["map_objects_generic.py","--observations",str(output/"object_clouds/observations.json"),
         "--output",str(output/"furniture_map")],
    ]
    if args.mesh:
        commands[-1].extend(["--mesh",str(args.mesh.resolve())])
    for command in commands:
        subprocess.run([sys.executable,str(ROOT/"tools"/command[0]),*command[1:]],check=True)


if __name__=="__main__":
    main()
