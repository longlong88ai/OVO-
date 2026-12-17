"""Run the pinned OVO Replica pipeline with the project's scene configuration."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import yaml
from prepare_assets import configure_hf_environment

ROOT = Path(__file__).resolve().parents[1]
OVO = ROOT / "external/OVO"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--config", type=Path,
                        help="Optional scene YAML. Defaults to project full-sequence config.")
    parser.add_argument("--frame-limit", type=int, help="Use 20 for a smoke test.")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--segment", action="store_true")
    parser.add_argument("--eval", action="store_true")
    args = parser.parse_args()
    if not any((args.run,args.segment,args.eval)):
        parser.error("Choose --run, --segment, and/or --eval.")
    for token in (args.scene, args.experiment):
        if not token or Path(token).name != token or token in {".", ".."}:
            parser.error("Scene and experiment must be a single directory name.")
    if not (OVO / "run_eval.py").is_file():
        raise FileNotFoundError("Run git submodule update --init --recursive first")
    cfg_path = OVO / "data/working/configs/Replica" / f"{args.scene}.yaml"
    config = args.config or ROOT / f"configs/replica/{args.scene}.yaml"
    if config.is_file():
        settings = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    elif args.config is not None:
        raise FileNotFoundError(config)
    else:
        settings = {"data":{"frame_limit":-1,"resize_ratio":.5},
                    "mapping":{"downscale_res":4,"map_every":10}}
    if args.frame_limit is not None:
        settings.setdefault("data", {})["frame_limit"] = args.frame_limit
    old_config = cfg_path.read_bytes() if cfg_path.exists() else None
    cfg_path.write_text(yaml.safe_dump(settings,sort_keys=False),encoding="utf-8")
    command = [sys.executable, "run_eval.py","--dataset_name","Replica",
               "--experiment_name",args.experiment,"--scenes",args.scene]
    command += [flag for flag, enabled in (
        ("--run",args.run),("--segment",args.segment),("--eval",args.eval)) if enabled]
    env = configure_hf_environment(os.environ.copy())
    env["DISABLE_WANDB"] = "true"
    paths = [OVO, OVO/"thirdParty/segment-anything-2", OVO/"thirdParty/perception_models"]
    env["PYTHONPATH"] = os.pathsep.join([*(str(p) for p in paths),env.get("PYTHONPATH","")])
    try:
        subprocess.run(command,cwd=OVO,env=env,check=True)
    finally:
        if old_config is None:
            cfg_path.unlink()
        else:
            cfg_path.write_bytes(old_config)


if __name__ == "__main__":
    main()
