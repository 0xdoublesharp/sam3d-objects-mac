"""Workspace storage shared by the interactive engine and refinement tools."""
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil

PROJECTS = Path(__file__).resolve().parents[1] / "projects"
STAGES = ("source", "prompts", "references", "generated", "refined", "rigged", "exports", "previews")


def asset_dir(name):
    parts = name.split("/")
    if len(parts) == 1 and not (PROJECTS / name / "generated").is_dir():
        parts.insert(0, "experiments")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]*", p) or p.endswith((".", " ")) for p in parts):
        raise ValueError("Choose an asset such as estfor/avatars/dragon-sorcerer")
    root = PROJECTS.joinpath(*parts)
    if root.resolve() != root or any((root / stage).is_symlink() for stage in STAGES):
        raise ValueError("Asset paths must be real directories inside projects")
    return root


def create_run(name, stage="generated", sources=(), prompt=None):
    root = asset_dir(name)
    if stage not in STAGES:
        raise ValueError(stage)
    for part in STAGES:
        (root / part).mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    dest = root / stage / stamp
    dest.mkdir()
    if sources:
        folder = root / "source" / stamp
        folder.mkdir()
        for i, path in enumerate(sources):
            shutil.copy2(path, folder / f"{i:03d}-{Path(path).name}")
    if prompt:
        (root / "prompts" / f"{stamp}.txt").write_text(prompt + "\n")
    return dest
