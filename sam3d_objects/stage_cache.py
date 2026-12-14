"""Local SAM intermediates. Published assets remain independent of Scratch."""
from __future__ import annotations

import hashlib
from importlib import metadata, util
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import zipfile

import numpy as np

ENGINE = Path(__file__).resolve().parents[1]
CHECKPOINTS = ENGINE / "checkpoints/hf/checkpoints"
ROOT = Path("/Volumes/Scratch/sam-3d/cache/stages-v1")
STAGE_LIMIT = 2 * 1024**3


def enabled():
    return os.environ.get("SAM3D_STAGE_CACHE", "1") != "0" and os.path.ismount("/Volumes/Scratch")


def _signature(path):
    """Large local weights are versioned by file identity and modification metadata."""
    path = path.resolve()
    stat = path.stat()
    return str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _runtime(stage):
    files = [Path(__file__), ENGINE / "sam3d_objects/uv_unwrap.py"]
    modules = ["numpy", "xatlas"] if stage == "uv" else ["numpy", "torch"]
    if stage != "uv":
        files = [ENGINE / "requirements-mps.lock.txt"]
        files += sorted((ENGINE / "sam3d_objects").rglob("*.py"))
        files += sorted((ENGINE / "sam3d_objects").rglob("*.metal"))
        if stage == "generation":
            files += [ENGINE / "cli.py", ENGINE / "notebook/inference.py"]
            files += sorted(CHECKPOINTS.glob("*.*"))
            hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
            hub = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
            moge = hub / "models--Ruicheng--moge-vitl"
            files += sorted(moge.glob("snapshots/*/model.pt")) + sorted(moge.glob("refs/*"))
            torch_home = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache/torch"))
            files += sorted((torch_home / "hub/checkpoints").glob("*.pth"))
            files += sorted((torch_home / "hub/facebookresearch_dinov2_main").rglob("*.py"))
        else:
            files += [ENGINE / "ply2glb.py", CHECKPOINTS / "slat_decoder_mesh.ckpt",
                      CHECKPOINTS / "slat_decoder_mesh.yaml"]
            if stage in ("source", "repaired"):
                modules += ["xatlas", "trimesh", "open3d", "scipy", "Pillow", "pyvista"]
                native = util.find_spec("_sam3d_uv_pack")
                if native and native.origin:
                    files.append(Path(native.origin))
    return (sys.version, platform.platform(), [(m, metadata.version(m)) for m in modules],
            [_signature(f) for f in files if f.is_file()])


def key(stage, settings, *inputs):
    if not enabled():
        return None
    try:
        h = hashlib.sha256(json.dumps([stage, settings, _runtime(stage)], sort_keys=True).encode())
        for item in inputs:
            if isinstance(item, Path):
                with item.open("rb") as file:
                    h.update(hashlib.file_digest(file, "sha256").digest())
            else:
                array = np.ascontiguousarray(item)
                h.update(str((array.shape, array.dtype.str)).encode())
                h.update(hashlib.sha256(array).digest())
        return ROOT / stage / (h.hexdigest() + ".npz")
    except (OSError, metadata.PackageNotFoundError, ValueError, ImportError) as exc:
        print(f"SAM cache unavailable for {stage}: {exc}", file=sys.stderr)
        return None


def load(path, fields):
    if path is None or not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as record:
            if record["key"].item() != path.stem or set(record.files) != set(fields) | {"key"}:
                return None
            return tuple(record[name] for name in fields)
    except (OSError, ValueError, KeyError, EOFError, TypeError, zipfile.BadZipFile):
        return None


def _trim(directory):
    """Keep the newest entries per stage. Ignore in-flight and unrelated files."""
    entries = []
    for path in directory.glob("*.npz"):
        if len(path.stem) != 64 or any(c not in "0123456789abcdef" for c in path.stem):
            continue
        if path.is_symlink():
            continue
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        entries.append((stat.st_mtime_ns, path, stat.st_size))
    size = 0
    for _, path, nbytes in sorted(entries, reverse=True):
        size += nbytes
        if size > STAGE_LIMIT:
            path.unlink(missing_ok=True)


def store(path, **arrays):
    if path is None:
        return
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
            tmp = Path(file.name)
            np.savez(file, key=path.stem, **arrays)
        tmp.replace(path)
        tmp = None
        _trim(path.parent)
    except (OSError, zipfile.LargeZipFile) as exc:
        print(f"SAM cache write skipped: {exc}", file=sys.stderr)
    finally:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def generation_key(views, masks, seed, steps):
    if seed is None or len(views) != len(masks):
        return None
    options = {k: v for k, v in os.environ.items() if k.startswith(
        ("SAM3D_MPS_", "SAM3D_FAST_INIT", "SAM3D_ATTENTION_", "SAM3D_CPU_WINDOW_",
         "SAM3D_DISTILLED_", "SPARSE_", "ATTN_", "PYTORCH_"))}
    return key("generation", [seed, steps, options],
               *(a for view, mask in zip(views, masks) for a in (view["rgb"], mask)))


def uv_layout(vertices, faces, unwrap):
    path = key("uv", None, vertices, faces)
    hit = load(path, ("mapping", "indices", "uvs"))
    if hit is not None:
        mapping, indices, uvs = hit
        if (mapping.ndim == 1 and indices.shape == faces.shape and uvs.shape == (len(mapping), 2)
                and mapping.dtype.kind == indices.dtype.kind == "u"
                and np.isfinite(uvs).all() and np.all((uvs >= 0) & (uvs <= 1))
                and indices.max(initial=0) < len(mapping) and mapping.max(initial=0) < len(vertices)
                and np.array_equal(mapping[indices], faces)):
            print("Reused UV layout for identical geometry", flush=True)
            return hit
    mapping, indices, uvs = unwrap(vertices, faces)
    store(path, mapping=mapping, indices=indices, uvs=uvs)
    return mapping, indices, uvs
