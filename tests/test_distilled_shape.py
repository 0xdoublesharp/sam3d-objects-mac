"""SAM3D_DISTILLED_SHAPE=1 samples the shape with the released four-step distilled mode."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import cli
from sam3d_objects import stage_cache


@pytest.fixture
def photo(tmp_path, monkeypatch):
    monkeypatch.setattr(stage_cache, 'ROOT', tmp_path / 'cache')
    monkeypatch.setattr(stage_cache.os.path, 'ismount', lambda path: True)
    monkeypatch.setattr(stage_cache, '_runtime', lambda stage: 'test')
    monkeypatch.delenv('SAM3D_STAGE_CACHE', raising=False)
    monkeypatch.delenv('SAM3D_DISTILLED_SHAPE', raising=False)
    monkeypatch.setenv('SAM3D_MANIFEST', str(tmp_path / 'manifest'))
    return [dict(path='photo', rgb=np.zeros((3, 4, 3), np.uint8))], [np.ones((3, 4), bool)]


@pytest.mark.parametrize('setting, shape_steps', [(None, 25), ('0', 25), ('1', 4)])
def test_only_the_shape_stage_is_distilled(photo, tmp_path, monkeypatch, setting, shape_steps):
    runs, totals = [], []

    class Inference:
        def __init__(self, *args, **kwargs):
            self._pipeline = self

        def run(self, image, **settings):
            runs.append(settings)
            raise FloatingPointError('stop before sampling')

    progress = cli.CliProgress
    monkeypatch.setitem(sys.modules, 'inference', SimpleNamespace(Inference=Inference))
    monkeypatch.setattr(cli, 'CliProgress', lambda total: totals.append(total) or progress(total=total))
    if setting is not None:
        monkeypatch.setenv('SAM3D_DISTILLED_SHAPE', setting)
    assert not cli.run_pipeline(*photo, str(tmp_path), 25, seed=9)
    settings, = runs
    assert settings['stage1_inference_steps'] == shape_steps
    assert bool(settings.get('use_stage1_distillation')) == (shape_steps == 4)
    assert settings['stage2_inference_steps'] == 25
    assert not settings.get('use_stage2_distillation')
    assert totals == [shape_steps + 25 + 5 + 18]


def test_distilled_results_are_cached_separately(photo, tmp_path, monkeypatch):
    standard = stage_cache.generation_key(*photo, 9, 10)
    monkeypatch.setenv('SAM3D_DISTILLED_SHAPE', '1')
    distilled = stage_cache.generation_key(*photo, 9, 10)
    assert distilled != standard
    stage_cache.store(distilled, splat=np.arange(4, dtype=np.uint8), latent=np.arange(2, dtype=np.uint8))
    assert cli.run_pipeline(*photo, str(tmp_path), 10, seed=9)
    assert (tmp_path / 'splat.ply').read_bytes() == bytes(range(4))
    # Four shape steps, ten detail steps and five fixed units, then the export.
    assert (tmp_path / 'manifest').read_text().split('\t')[1:3] == ['19', '37']
