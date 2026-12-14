import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from sam3d_objects import stage_cache as cache

runtime = cache._runtime


@pytest.fixture(autouse=True)
def local_store(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "ROOT", tmp_path / "cache")
    monkeypatch.setattr(cache.os.path, "ismount", lambda path: True)
    monkeypatch.delenv("SAM3D_STAGE_CACHE", raising=False)
    monkeypatch.setattr(cache, "_runtime", lambda stage: "test")


def test_fixed_seed_reuse_is_sensitive_to_each_view_and_mask(tmp_path, monkeypatch):
    import cli
    views = [dict(path=str(i), rgb=np.full((3, 4, 3), i, np.uint8)) for i in (1, 2)]
    masks = [np.ones((3, 4), bool) for _ in views]
    masks[1][0, 0] = False
    key = cache.generation_key(views, masks, 9, 10)
    assert key != cache.generation_key(views, masks, 8, 10)
    assert key != cache.generation_key(views, masks, 9, 9)
    assert key != cache.generation_key(views[::-1], masks, 9, 10)
    assert key != cache.generation_key(views, masks[::-1], 9, 10)
    views[1]["rgb"][0, 0, 1] += 1
    assert key != cache.generation_key(views, masks, 9, 10)
    views[1]["rgb"][0, 0, 1] -= 1
    monkeypatch.setenv("SAM3D_REPAIR_PROFILE", "protected-detail")
    assert key == cache.generation_key(views, masks, 9, 10)
    cache.store(key, splat=np.arange(4, dtype=np.uint8), latent=np.array([7], np.uint8))
    monkeypatch.setenv("SAM3D_MANIFEST", str(tmp_path / "manifest"))
    monkeypatch.setenv("SAM3D_SEED", "9")
    assert cli.run_pipeline(views, masks, str(tmp_path), 10)
    assert (tmp_path / "splat.ply").read_bytes() == bytes(range(4))
    assert (tmp_path / "slat.pt").read_bytes() == bytes([7])
    assert (tmp_path / "manifest").read_text().split("\t")[:3] == [str(tmp_path), "25", "43"]
    assert Image.open(tmp_path / "extracted_view_02.png").getpixel((0, 0)) == (2, 2, 2, 0)
    assert (tmp_path / "input_views.txt").read_text() == "1\t1\n2\t2\n"


def test_file_bytes_and_model_identity_invalidate_hits(tmp_path, monkeypatch):
    source = tmp_path / "slat.pt"
    source.write_bytes(b"latent")
    key = cache.key("decoded", ["cpu"], source)
    copy = tmp_path / "copy"
    copy.write_bytes(source.read_bytes())
    assert key == cache.key("decoded", ["cpu"], copy)
    source.write_bytes(b"edited")
    assert key != cache.key("decoded", ["cpu"], source)
    monkeypatch.setattr(cache, "_runtime", lambda stage: "updated")
    assert key != cache.key("decoded", ["cpu"], copy)


def test_installed_weight_change_and_random_seed_behavior(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_runtime", runtime)
    monkeypatch.setattr(cache, "CHECKPOINTS", tmp_path)
    monkeypatch.setattr(cache, "ENGINE", tmp_path)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    views = [{"rgb": np.zeros((2, 2, 3), np.uint8)}]
    masks = [np.ones((2, 2), bool)]
    assert cache.generation_key(views, masks, None, 10) is None
    checkpoint = tmp_path / "ss_generator.ckpt"
    checkpoint.write_bytes(b"model")
    first = cache.generation_key(views, masks, 9, 10)
    assert first is not None
    assert first == cache.generation_key(views, masks, 9, 10)
    checkpoint.write_bytes(b"replacement")
    assert first != cache.generation_key(views, masks, 9, 10)


def test_generation_key_covers_the_attention_kernel(tmp_path, monkeypatch):
    monkeypatch.delenv("SAM3D_MPS_FUSED_ATTN", raising=False)
    monkeypatch.setattr(cache, "_runtime", runtime)
    monkeypatch.setattr(cache, "CHECKPOINTS", tmp_path / "checkpoints")
    monkeypatch.setattr(cache, "ENGINE", tmp_path)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    kernel = tmp_path / "sam3d_objects" / "kernel.metal"
    kernel.parent.mkdir()
    kernel.write_text("first")
    views, masks = [{"rgb": np.zeros((2, 2, 3), np.uint8)}], [np.ones((2, 2), bool)]
    key = lambda: cache.generation_key(views, masks, 9, 10)
    first = key()
    assert first is not None and first == key()
    with monkeypatch.context() as scope:
        scope.setenv("SAM3D_MPS_FUSED_ATTN", "0")
        assert first != key()
    kernel.write_text("second kernel")
    assert first != key()


def test_damaged_disabled_or_mismatched_cache_is_a_miss(monkeypatch):
    key = cache.key("decoded", [])
    cache.store(key, field=np.arange(3))
    assert cache.load(key, ("other",)) is None
    other = cache.key("decoded", [1])
    other.write_bytes(key.read_bytes())
    assert cache.load(other, ("field",)) is None
    key.write_bytes(key.read_bytes()[:39])
    assert cache.load(key, ("field",)) is None
    monkeypatch.setenv("SAM3D_STAGE_CACHE", "0")
    assert cache.key("decoded", []) is None


def test_cache_size_is_bounded_without_touching_unrelated_files(monkeypatch):
    key = cache.key("decoded", [1])
    cache.store(key, field=np.arange(10))
    other = key.with_name("unrelated.npz")
    other.write_bytes(b"preserve")
    monkeypatch.setattr(cache, "STAGE_LIMIT", key.stat().st_size)
    newer = cache.key("decoded", [2])
    cache.os.utime(key, (1, 1))
    cache.store(newer, field=np.arange(10))
    assert newer.exists() and not key.exists()
    assert other.read_bytes() == b"preserve"


def test_uv_reuse_requires_exact_geometry_and_valid_mapping():
    calls = []
    vertices = np.eye(3, dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.uint32)

    def unwrap(v, f):
        calls.append(1)
        return np.arange(3, dtype=np.uint32), f, v[:, :2]

    first = cache.uv_layout(vertices, faces, unwrap)
    hit = cache.uv_layout(vertices.copy(), faces.copy(), unwrap)
    for a, b in zip(first, hit):
        np.testing.assert_array_equal(a, b)
    assert len(calls) == 1
    path = cache.key("uv", None, vertices, faces)
    cache.store(path, mapping=first[0], indices=faces[:, ::-1], uvs=first[2])
    cache.uv_layout(vertices, faces, unwrap)
    cache.uv_layout(vertices * .5, faces, unwrap)
    cache.uv_layout(vertices, faces[:, ::-1], unwrap)
    assert len(calls) == 4


def test_changed_unwrap_method_does_not_reuse_old_layouts(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_runtime", runtime)
    monkeypatch.setattr(cache, "ENGINE", tmp_path)
    method = tmp_path / "sam3d_objects" / "uv_unwrap.py"
    method.parent.mkdir()
    method.write_text("one piece")
    vertices, faces = np.eye(3, dtype=np.float32), np.array([[0, 1, 2]], dtype=np.uint32)
    first = cache.key("uv", None, vertices, faces)
    assert first is not None
    assert first == cache.key("uv", None, vertices, faces)
    method.write_text("several pieces")
    assert first != cache.key("uv", None, vertices, faces)


def test_detailed_hit_revalidates_and_changes_to_repair_or_texture_miss(tmp_path, monkeypatch):
    import ply2glb
    import trimesh
    mesh = trimesh.creation.box()
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.zeros((len(mesh.vertices), 2)), image=Image.new("RGB", (2, 2), "white"))
    (tmp_path / "splat.ply").write_bytes(b"splat")
    (tmp_path / "slat.pt").write_bytes(b"latent")
    monkeypatch.setattr(ply2glb, "parse_args", lambda: SimpleNamespace(
        folder=str(tmp_path), output=None, target_vertices=None))
    monkeypatch.setenv("SAM3D_SOURCE_ONLY", "1")
    monkeypatch.setattr(ply2glb, "choose_export_device", lambda: "cpu")
    monkeypatch.setattr(ply2glb, "configure_export_threads", lambda: None)
    original = cache.load
    first = []

    def capture(path, fields):
        if not first:
            first.append(path)
            cache.store(path, glb=np.frombuffer(mesh.export(file_type="glb"), np.uint8),
                        report=np.empty(0, np.uint8))
        return original(path, fields)

    monkeypatch.setattr(cache, "load", capture)
    ply2glb.main()
    status = json.loads((tmp_path / "export-status.json").read_text())
    assert status["geometry"][0]["strict_watertight"]
    assert not status["strict_validation_reused"]
    assert (tmp_path / "mesh.obj").is_file()
    (tmp_path / "mesh.glb").unlink()
    def miss(*args):
        raise RuntimeError("new export")
    monkeypatch.setattr(ply2glb, "load_slat", miss)
    for name, value in [("SAM3D_REPAIR_PROFILE", "protected-detail"), ("SAM3D_TEXTURE_SIZE", "512"),
                        ("SAM3D_GAME_REBUILD_SOURCE_GLB", "1")]:
        with monkeypatch.context() as ctx:
            ctx.setenv(name, value)
            with pytest.raises(RuntimeError, match="new export"):
                ply2glb.main()
    from sam3d_objects import surface_repair
    monkeypatch.setattr(surface_repair, "repair_surface", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="new export"):
        ply2glb.main()


def test_restored_repair_preserves_normals_but_never_restores_certificates(monkeypatch):
    import trimesh
    from sam3d_objects import surface_repair
    from sam3d_objects.model.backbone.tdfy_dit.utils import postprocessing_utils as post
    box = trimesh.creation.box()
    mesh = SimpleNamespace(vertices=torch.tensor(box.vertices), faces=torch.tensor(box.faces),
                           vertex_attrs=torch.zeros(len(box.vertices), 3))
    calls = []

    def repair(vertices, faces, resolution, **kwargs):
        calls.append(resolution)
        report = dict(status="unchanged", seconds=.1,
                      geometry=surface_repair.geometry_report(vertices, faces))
        return SimpleNamespace(vertices=vertices, faces=faces, report=report)

    monkeypatch.setattr(surface_repair, "repair_surface", repair)
    monkeypatch.setattr(post, "postprocess_mesh", lambda v, f, **kwargs: (v, f))

    def export(resolution):
        return post.to_glb(None, mesh, with_texture_baking=False, surface_repair=True,
                           repair_resolution=resolution, cache_repaired_surface=True)

    original = export(192)
    restored = export(192)
    assert original._sam3d_geometry_certificate
    assert not hasattr(restored, "_sam3d_geometry_certificate")
    for name in ("vertices", "faces", "vertex_normals"):
        np.testing.assert_array_equal(getattr(original, name), getattr(restored, name))
    export(128)
    mesh.vertices[0, 0] += .05
    export(128)
    assert calls == [192, 128, 128]


def test_fast_initialization_scope_is_limited_to_replaced_parameters():
    from sam3d_objects.model.checkpoint_init import CheckpointInit, constructing_checkpoint_model
    source = torch.nn.Linear(256, 256)
    with pytest.raises(RuntimeError, match="interrupted"):
        with CheckpointInit():
            assert constructing_checkpoint_model()
            layer = torch.nn.Linear(256, 256)
            assert torch.count_nonzero(layer.weight) == 0
            assert torch.count_nonzero(layer.bias) > 0
            assert torch.count_nonzero(torch.empty(65536).normal_()) > 0
            raise RuntimeError("interrupted")
    assert not constructing_checkpoint_model()
    layer.load_state_dict(source.state_dict(), strict=True)
    assert torch.equal(layer.weight, source.weight)
    assert torch.count_nonzero(torch.nn.Linear(256, 256).weight) > 0
