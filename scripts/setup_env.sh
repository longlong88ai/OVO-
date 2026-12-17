#!/usr/bin/env bash
# Recreate isolated environments on Ubuntu or WSL2, without changing system Python.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
profile=all
python_bin=python3.11
torch_index=https://download.pytorch.org/whl/cu121
while (($#)); do
  case "$1" in
    --profile) profile="$2"; shift 2;;
    --python) python_bin="$2"; shift 2;;
    --torch-index) torch_index="$2"; shift 2;;
    --help) echo "Usage: bash scripts/setup_env.sh [--profile all|ovo|yolo] [--python /path/to/python3.11] [--torch-index WHEEL_INDEX]"; exit 0;;
    *) echo "Unknown option: $1" >&2; exit 2;;
  esac
done
case "$profile" in all|ovo|yolo) ;; *) echo "Invalid profile" >&2; exit 2;; esac
"$python_bin" -c 'import sys; assert sys.version_info[:2]==(3,11), "Use Python 3.11"' 
create_env() {
  local path="$1" req="$2"
  "$python_bin" -m venv "$path"
  local py="$path/bin/python"
  "$py" -m pip install --upgrade pip "setuptools==65.5.0" "wheel==0.48.0"
  "$py" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url "$torch_index"
  "$py" -m pip install -r "$req"
  "$py" -m pip check
}
if [[ "$profile" == all || "$profile" == ovo ]]; then
  git submodule update --init --recursive
  create_env "$root/.venv_ovo" requirements-ovo.txt
  py="$root/.venv_ovo/bin/python"
  # Use pinned upstream source directly. Full Perception training extras are
  # not needed for SigLIP OVO; SAM2 postprocessing is disabled in the upstream run.
  PYTHONPATH="$root/external/OVO:$root/external/OVO/thirdParty/segment-anything-2:$root/external/OVO/thirdParty/perception_models" "$py" -c 'import torch,open3d,open_clip,sam2,hydra,iopath; import core.vision_encoder.pe; print("OVO CUDA:",torch.cuda.is_available()); print("GPU:",torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")'
fi
if [[ "$profile" == all || "$profile" == yolo ]]; then
  git submodule update --init external/OVO
  create_env "$root/.venv_yolo" requirements-office2.txt
  "$root/.venv_yolo/bin/python" -c 'import torch,ultralytics,cv2,plyfile; print("YOLO CUDA:",torch.cuda.is_available())'
fi
echo "Environment setup complete. Next use tools/prepare_assets.py and scripts/run_demo.sh."
