#!/usr/bin/env bash
# Run a portable Replica demo, using the locally prepared models and data.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
scene=office2
mode=all
stride=50
full_ovo=false
while (($#)); do
  case "$1" in
    --scene) scene="$2"; shift 2;;
    --mode) mode="$2"; shift 2;;
    --stride) stride="$2"; shift 2;;
    --full-ovo) full_ovo=true; shift;;
    --help) echo "Usage: bash scripts/run_demo.sh [--scene office2|room0|...] [--mode all|ovo|rgbd] [--stride 50] [--full-ovo]"; exit 0;;
    *) echo "Unknown option: $1" >&2; exit 2;;
  esac
done
case "$mode" in all|ovo|rgbd) ;; *) echo 'Invalid mode' >&2; exit 2;; esac
[[ "$scene" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid scene' >&2; exit 2; }
scene_dir="$root/external/OVO/data/input/Datasets/Replica/$scene"
mesh="$scene_dir/../${scene}_mesh.ply"
[[ -f "$scene_dir/traj.txt" && -f "$mesh" ]] || { echo "Prepare Replica data first: tools/prepare_assets.py" >&2; exit 2; }
run="demo_${scene}_$(date +%Y%m%d_%H%M%S)"
output="$root/pointcloud_results/$run"
mkdir -p "$root/pointcloud_results"
mkdir "$output"
if [[ "$mode" == all || "$mode" == ovo ]]; then
  py="${OVO_PYTHON:-$root/.venv_ovo/bin/python}"
  if [[ "$full_ovo" == true ]]; then
    "$py" tools/run_ovo_replica.py --scene "$scene" --experiment "$run" --run --segment --eval
    result="$root/external/OVO/data/output/Replica/$run"
    "$py" tools/export_ovo_results.py --scene-dir "$result/$scene" --mesh "$mesh" \
      --labels "$result/replica/$scene.txt" --queries chair table sofa --output "$output/ovo"
  else
    "$py" tools/run_ovo_replica.py --scene "$scene" --experiment "$run" --frame-limit 20 --run
    result="$root/external/OVO/data/output/Replica/$run"
    "$py" tools/export_ovo_results.py --scene-dir "$result/$scene" --queries chair table sofa --output "$output/ovo"
  fi
fi
if [[ "$mode" == all || "$mode" == rgbd ]]; then
  py="${YOLO_PYTHON:-$root/.venv_yolo/bin/python}"
  "$py" tools/run_rgbd_objects.py --scene-dir "$scene_dir" --mesh "$mesh" \
    --stride "$stride" --coordinate-system "Replica $scene world" --output "$output/rgbd"
fi
echo "Demo outputs: $output"
