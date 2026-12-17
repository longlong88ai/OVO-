"""Download or import the exact validated model weights and Replica data."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OVO = ROOT / "external/OVO"
CACHE = ROOT / ".cache" / "huggingface"
MANIFEST = json.loads((ROOT / "configs/assets.json").read_text(encoding="utf-8"))


def verify(path, spec):
    if not path.is_file() or path.stat().st_size != spec["bytes"]:
        raise ValueError(f"Missing file or incorrect size: {path} (expected {spec['bytes']:,} bytes)")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != spec["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}; obtain the exact version in configs/assets.json")
    print(f"Verified {path.name}: {spec['bytes']:,} bytes", flush=True)


def import_file(source, target, spec):
    source = source.resolve()
    verify(source, spec)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".importing")
    if temp.exists():
        temp.unlink()
    try:
        try:
            os.link(source, temp)
        except OSError:
            shutil.copy2(source, temp)
            verify(temp, spec)
        temp.replace(target)
    finally:
        if temp.exists():
            temp.unlink()


def curl_download(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--retry-delay", "2",
                    "--connect-timeout", "20", "--continue-at", "-", "--output", str(target), url],
                   check=True)


def prepare_file(key, asset_dir, verify_only):
    spec = MANIFEST[key]
    target = ROOT / spec["destination"]
    if target.is_file():
        verify(target, spec)
        return
    if verify_only:
        raise FileNotFoundError(target)
    if asset_dir is not None and (asset_dir / spec["file"]).is_file():
        import_file(asset_dir / spec["file"], target, spec)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    if partial.is_file() and partial.stat().st_size == spec["bytes"]:
        verify(partial, spec)
        partial.replace(target)
        return
    if partial.is_file() and partial.stat().st_size > spec["bytes"]:
        raise ValueError(f"Partial file is unexpectedly large: {partial}; rename it before retrying")
    if key == "fusion":
        try:
            import gdown
        except ModuleNotFoundError as exc:
            raise RuntimeError("Install gdown (pip install gdown==5.2.0) to download the OVO fusion weight") from exc
        try:
            result = gdown.download(id=spec["drive_id"], output=str(partial), resume=True, quiet=False)
        except Exception as exc:
            raise RuntimeError(f"OVO fusion download failed. Obtain {spec['url']} and use --asset-dir.") from exc
        if not result:
            raise RuntimeError(f"OVO fusion download failed. Obtain {spec['url']} and use --asset-dir.")
    else:
        curl_download(spec["url"], partial)
    verify(partial, spec)
    partial.replace(target)


def siglip_model_dir():
    return CACHE / "hub" / ("models--" + MANIFEST["siglip"]["repo_id"].replace("/", "--"))


def prepare_siglip(asset_dir, verify_only):
    spec = MANIFEST["siglip"]
    model_dir = siglip_model_dir()
    snapshot = model_dir / "snapshots" / spec["revision"]
    missing = [name for name in spec["files"] if not (snapshot / name).is_file()]
    if missing and verify_only:
        raise FileNotFoundError(f"SigLIP cache missing {missing}; run prepare_assets.py --profile ovo")
    if missing:
        if asset_dir is not None and all((asset_dir / "siglip" / name).is_file() for name in spec["files"]):
            for name in missing:
                import_file(asset_dir / "siglip" / name, snapshot / name, spec["files"][name])
        else:
            from huggingface_hub import snapshot_download
            downloaded = Path(snapshot_download(repo_id=spec["repo_id"],revision=spec["revision"],
                            allow_patterns=list(spec["files"]),cache_dir=str(CACHE / "hub")))
            if downloaded.resolve() != snapshot.resolve():
                raise RuntimeError(f"Unexpected SigLIP snapshot directory: {downloaded}")
    for name, file_spec in spec["files"].items():
        verify(snapshot / name, file_spec)
    # The pinned OVO OpenCLIP interface resolves the default revision. Set the
    # main ref only in this repository's private cache, then use offline mode.
    refs = model_dir / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(spec["revision"], encoding="ascii")
    (CACHE / "siglip_verified.json").write_text(
        json.dumps({"repo_id":spec["repo_id"],"revision":spec["revision"]}, indent=2),
        encoding="utf-8")


def configure_hf_environment(env):
    """Use the verified project-local cache when available, otherwise normal HF defaults."""
    if (CACHE / "siglip_verified.json").is_file():
        env["HF_HOME"] = str(CACHE)
        env["HF_HUB_CACHE"] = str(CACHE / "hub")
        env["HUGGINGFACE_HUB_CACHE"] = str(CACHE / "hub")
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    return env


def verify_scene(replica, scene):
    base = replica / scene
    pairs = sorted((base / "results").glob("frame*.jpg"))
    depths = sorted((base / "results").glob("depth*.png"))
    if not pairs or len(pairs) != len(depths):
        raise ValueError(f"Incomplete RGB-D sequence: {base}")
    suffixes = [p.stem.removeprefix("frame") for p in pairs]
    if suffixes != [p.stem.removeprefix("depth") for p in depths]:
        raise ValueError(f"RGB and depth frame IDs differ in {base}")
    with (base / "traj.txt").open(encoding="utf-8") as stream:
        rows = [line.split() for line in stream if line.strip()]
    if len(rows) != len(pairs) or any(len(row) != 16 for row in rows):
        raise ValueError(f"Pose count or 4x4 format invalid in {base}")
    if not (replica / f"{scene}_mesh.ply").is_file():
        raise FileNotFoundError(replica / f"{scene}_mesh.ply")
    if not (replica / "semantic_gt" / f"{scene}.txt").is_file():
        raise FileNotFoundError(f"Missing official OVO semantic GT for {scene}")
    print(f"Verified Replica {scene}: {len(pairs):,} RGB-D frame pairs, pose rows and mesh", flush=True)


def extract_scene(archive_path, replica, scenes):
    """Extract only requested official scenes from the Replica archive."""
    with zipfile.ZipFile(archive_path) as archive:
        entries = archive.infolist()
        for scene in scenes:
            matched = []
            for entry in entries:
                parts = PurePosixPath(entry.filename).parts
                # Accept either archive root Replica/ or the scene at archive root.
                if parts and parts[0] == "Replica":
                    parts = parts[1:]
                if not parts or ".." in parts or PurePosixPath(entry.filename).is_absolute():
                    continue
                if parts[0] == scene or parts[0] == f"{scene}_mesh.ply":
                    matched.append((entry, parts))
            if not matched:
                raise ValueError(f"Scene {scene} is absent from {archive_path}")
            # Stage each scene to avoid leaving partial scene data on failed extraction.
            with tempfile.TemporaryDirectory(dir=replica) as temporary:
                temporary = Path(temporary)
                for entry, parts in matched:
                    target = temporary.joinpath(*parts)
                    if entry.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(entry) as source, target.open("wb") as out:
                            shutil.copyfileobj(source,out,1024*1024)
                for filename in (scene, f"{scene}_mesh.ply"):
                    original = temporary / filename
                    target = replica / filename
                    if not target.exists():
                        original.rename(target)
                    elif original.is_dir():
                        # A previous extraction may have left a partial scene.
                        # Fill missing files without overwriting existing data.
                        for file in original.rglob("*"):
                            destination = target / file.relative_to(original)
                            if file.is_file() and not destination.exists():
                                destination.parent.mkdir(parents=True, exist_ok=True)
                                file.rename(destination)


def prepare_replica(args):
    replica = OVO / "data/input/Datasets/Replica"
    if args.replica_dir:
        source = args.replica_dir.resolve()
        if not source.is_dir():
            raise FileNotFoundError(source)
        if replica.is_symlink() and replica.resolve() != source:
            raise ValueError(f"Existing Replica link points elsewhere: {replica}")
        replica.mkdir(parents=True, exist_ok=True)
        # Link only selected scenes and meshes; do not modify the source directory.
        if replica.resolve() != source:
            for scene in args.scenes:
                if not scene or Path(scene).name != scene or scene in {".", ".."}:
                    raise ValueError(f"Invalid scene name: {scene}")
                for name in (scene, f"{scene}_mesh.ply"):
                    target = replica / name
                    original = source / name
                    if not original.exists():
                        raise FileNotFoundError(original)
                    if not target.exists():
                        target.symlink_to(original, target_is_directory=original.is_dir())
    else:
        replica.mkdir(parents=True,exist_ok=True)
    gt = replica / "semantic_gt"
    if not gt.exists():
        # This writes a link into the data directory, never copies GT predictions.
        gt.symlink_to(OVO / "data/input/replica_semantic_gt",target_is_directory=True)
    scenes = args.scenes
    for scene in scenes:
        if not scene or Path(scene).name!=scene or scene in {".",".."}:
            raise ValueError(f"Invalid scene name: {scene}")
    missing = [scene for scene in scenes if not ((replica/scene/"traj.txt").is_file()
               and (replica/f"{scene}_mesh.ply").is_file())]
    if missing:
        if args.verify_only:
            raise FileNotFoundError(f"Replica scenes missing: {missing}")
        if args.replica_zip:
            archive = args.replica_zip.resolve()
        elif args.download_replica:
            archive = ROOT / ".cache/Replica.zip"
            if not archive.is_file() or archive.stat().st_size != MANIFEST["replica"]["archive_bytes"]:
                curl_download(MANIFEST["replica"]["url"],archive)
            if archive.stat().st_size != MANIFEST["replica"]["archive_bytes"]:
                raise ValueError("Unexpected Replica archive size")
        else:
            raise FileNotFoundError(f"Missing Replica scenes {missing}; pass --download-replica, --replica-dir or --replica-zip")
        extract_scene(archive,replica,missing)
    for scene in scenes:
        verify_scene(replica,scene)



def export_assets(directory, profile):
    directory=directory.resolve()
    directory.mkdir(parents=True,exist_ok=False)
    def transfer(source,target):
        target.parent.mkdir(parents=True,exist_ok=True)
        try:
            os.link(source.resolve(),target)
        except OSError:
            shutil.copy2(source,target)
    if profile in ("all","yolo"):
        spec=MANIFEST["yolo"]
        transfer(ROOT/spec["destination"],directory/spec["file"])
    if profile in ("all","ovo"):
        for key in ("sam2","fusion"):
            spec=MANIFEST[key]
            transfer(ROOT/spec["destination"],directory/spec["file"])
        snapshot=siglip_model_dir()/"snapshots"/MANIFEST["siglip"]["revision"]
        for name in MANIFEST["siglip"]["files"]:
            transfer(snapshot/name,directory/"siglip"/name)
    shutil.copy2(ROOT/"configs/assets.json",directory/"assets.json")
    print(f"Portable verified weights prepared at {directory}",flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=("all","ovo","yolo","data"),default="all")
    parser.add_argument("--asset-dir",type=Path,help="Offline source directory with yolo11n-seg.pt, sam2.1_hiera_large.pt, model.pt and siglip/ files.")
    parser.add_argument("--verify-only",action="store_true",help="Verify already prepared files instead of downloading.")
    parser.add_argument("--export-assets",type=Path,help="Pack verified model files into a portable local directory; use --asset-dir on another computer.")
    parser.add_argument("--prepare-replica",action="store_true")
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--download-replica",action="store_true",help="Download the 12.4 GB official archive and extract requested scenes.")
    group.add_argument("--replica-dir",type=Path,help="Reuse a locally extracted Replica directory.")
    group.add_argument("--replica-zip",type=Path,help="Extract scenes from an already downloaded archive.")
    parser.add_argument("--scenes",nargs="+",default=["office2"])
    args=parser.parse_args()
    if args.profile in ("all","ovo") and not (OVO/"run_eval.py").is_file():
        raise FileNotFoundError("Initialize Git submodules first: git submodule update --init --recursive")
    if args.profile in ("all","yolo"):
        prepare_file("yolo",args.asset_dir,args.verify_only)
    if args.profile in ("all","ovo"):
        prepare_file("sam2",args.asset_dir,args.verify_only)
        prepare_file("fusion",args.asset_dir,args.verify_only)
        prepare_siglip(args.asset_dir,args.verify_only)
    if args.profile=="data" or args.prepare_replica or args.download_replica or args.replica_dir or args.replica_zip:
        prepare_replica(args)
    if args.export_assets:
        if args.profile=="data":
            parser.error("Choose a model profile to export weights")
        export_assets(args.export_assets,args.profile)
    print("Requested assets are ready.",flush=True)


if __name__=="__main__":
    main()
