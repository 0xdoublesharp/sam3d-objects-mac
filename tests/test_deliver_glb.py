import hashlib
import importlib
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from test_rebake_texture import pack_glb, unpack_glb


def tool():
    assert (Path(__file__).parents[1] / 'tools/deliver_glb.py').exists(), 'delivery tool is missing'
    return importlib.import_module('tools.deliver_glb')


def encoded(pixels, **options):
    stream = io.BytesIO()
    Image.fromarray(pixels).save(stream, format='PNG', **options)
    return stream.getvalue()


class Model:
    """A small skinned, animated, textured GLB that tests can bend before writing it."""

    def __init__(self, indices=(0, 1, 2, 0, 2, 3), vertices=4, pixels=None):
        self.binary, self.accessors, self.views = bytearray(), [], []
        rng = np.random.default_rng(3)
        self.pixels = rng.integers(0, 40, (64, 64, 3), np.uint8) if pixels is None else pixels
        attributes = {
            'POSITION': self.accessor(rng.random((vertices, 3), '<f4'), 'VEC3'),
            'TEXCOORD_0': self.accessor(rng.random((vertices, 2), '<f4'), 'VEC2'),
            'JOINTS_0': self.accessor(np.zeros((vertices, 4), '<u2'), 'VEC4', 5123),
            'WEIGHTS_0': self.accessor(np.tile(np.float32([1, 0, 0, 0]), (vertices, 1)), 'VEC4')}
        primitive = {'attributes': attributes, 'material': 0,
                     'indices': self.accessor(np.array(indices, '<u4'), 'SCALAR', 5125)}
        bind = self.accessor(np.eye(4, dtype='<f4').reshape(1, 16), 'MAT4')
        clip = {'input': self.accessor(np.float32([[0], [1]]), 'SCALAR'),
                'output': self.accessor(np.float32([[0, 0, 0, 1], [0, 0, 1, 0]]), 'VEC4')}
        self.doc = {
            'asset': {'version': '2.0', 'extras': {'keep': [1, {'index': 7}]}}, 'scene': 0,
            'scenes': [{'nodes': [0, 1]}], 'nodes': [{'mesh': 0, 'skin': 0}, {'name': 'hip'}],
            'meshes': [{'name': 'body', 'primitives': [primitive]}],
            'skins': [{'joints': [1], 'inverseBindMatrices': bind}],
            'animations': [{'name': 'idle', 'samplers': [clip],
                            'channels': [{'sampler': 0, 'target': {'node': 1, 'path': 'rotation'}}]}],
            'materials': [{'name': 'skin', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}}}],
            'samplers': [{'wrapS': 33071}], 'textures': [], 'images': [],
            'accessors': self.accessors, 'bufferViews': self.views, 'buffers': [{}]}
        self.texture(encoded(self.pixels, compress_level=1))

    def view(self, payload):
        self.binary.extend(b'\0' * (-len(self.binary) % 4))
        self.views.append({'buffer': 0, 'byteOffset': len(self.binary), 'byteLength': len(payload)})
        self.binary.extend(payload)
        return len(self.views) - 1

    def accessor(self, array, kind, component=5126):
        self.accessors.append({'bufferView': self.view(array.tobytes()), 'componentType': component,
                               'count': len(array), 'type': kind})
        return len(self.accessors) - 1

    def texture(self, payload, mime='image/png'):
        self.doc['images'].append({'bufferView': self.view(payload), 'mimeType': mime})
        self.doc['textures'].append({'source': len(self.doc['images']) - 1, 'sampler': 0})
        return len(self.doc['textures']) - 1

    def write(self, path):
        self.doc['buffers'][0]['byteLength'] = len(self.binary)
        pack_glb(path, self.doc, bytes(self.binary))
        return path


def values(doc, data, index):
    accessor = doc['accessors'][index]
    view = doc['bufferViews'][accessor['bufferView']]
    dtype = {5126: '<f4', 5125: '<u4', 5123: '<u2'}[accessor['componentType']]
    width = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}[accessor['type']]
    start = view.get('byteOffset', 0) + accessor.get('byteOffset', 0)
    return np.frombuffer(data, dtype, accessor['count'] * width, start).reshape(-1, width)


def image(doc, data, slot):
    texture = doc['textures'][slot['index']]
    source = texture.get('source', texture.get('extensions', {}).get('EXT_texture_webp', {}).get('source'))
    view = doc['bufferViews'][doc['images'][source]['bufferView']]
    return Image.open(io.BytesIO(data[view['byteOffset']:view['byteOffset'] + view['byteLength']]))


def base(doc):
    return doc['materials'][0]['pbrMetallicRoughness']['baseColorTexture']


def deliver(model, tmp_path, **options):
    source, output = model.write(tmp_path / 'source.glb'), tmp_path / 'small.glb'
    before = source.read_bytes()
    report = tool().deliver(source, output, **options)
    assert source.read_bytes() == before
    return (*unpack_glb(output), report, output)


def test_keeps_every_mesh_skin_and_clip_value(tmp_path):
    model = Model()
    doc, data, report, output = deliver(model, tmp_path)
    original = bytes(model.binary)
    old, new = model.doc['meshes'][0]['primitives'][0], doc['meshes'][0]['primitives'][0]
    for name in old['attributes']:
        np.testing.assert_array_equal(values(doc, data, new['attributes'][name]),
                                      values(model.doc, original, old['attributes'][name]))
    np.testing.assert_array_equal(values(doc, data, new['indices']), values(model.doc, original, old['indices']))
    np.testing.assert_array_equal(values(doc, data, doc['skins'][0]['inverseBindMatrices']), np.eye(4).reshape(1, 16))
    sampler = doc['animations'][0]['samplers'][0]
    np.testing.assert_array_equal(values(doc, data, sampler['output']), [[0, 0, 0, 1], [0, 0, 1, 0]])
    for key in ('asset', 'scene', 'scenes', 'nodes', 'samplers'):
        assert doc[key] == model.doc[key]
    assert doc['animations'][0]['channels'] == model.doc['animations'][0]['channels']
    np.testing.assert_array_equal(np.array(image(doc, data, base(doc))), model.pixels)
    assert report['output_bytes'] == output.stat().st_size < report['source_bytes']
    assert report['output_sha256'] == hashlib.sha256(output.read_bytes()).hexdigest()


def test_drops_the_atlas_a_rebake_left_behind(tmp_path):
    model = Model()
    rebaked = np.random.default_rng(9).integers(0, 60, (128, 128, 3), np.uint8)
    base(model.doc)['index'] = model.texture(encoded(rebaked))
    doc, data, report, _ = deliver(model, tmp_path)
    assert len(doc['images']) == len(doc['textures']) == 1
    np.testing.assert_array_equal(np.array(image(doc, data, base(doc))), rebaked)
    assert [(item['width'], item['height']) for item in report['removed_images']] == [(64, 64)]


def test_drops_unused_vertex_data_and_renumbers_the_rest(tmp_path):
    model = Model()
    # Put the unused entries first, so every reference has to move.
    model.accessors.insert(0, {'bufferView': model.view(b'\1' * 4096), 'componentType': 5126, 'count': 1024, 'type': 'SCALAR'})
    primitive = model.doc['meshes'][0]['primitives'][0]
    primitive['attributes'] = {name: index + 1 for name, index in primitive['attributes'].items()}
    primitive['indices'] += 1
    model.doc['skins'][0]['inverseBindMatrices'] += 1
    clip = model.doc['animations'][0]['samplers'][0]
    clip.update(input=clip['input'] + 1, output=clip['output'] + 1)
    doc, data, *_ = deliver(model, tmp_path)
    assert len(doc['accessors']) == len(model.accessors) - 1
    assert b'\1' * 4096 not in data
    np.testing.assert_array_equal(values(doc, data, doc['skins'][0]['inverseBindMatrices']), np.eye(4).reshape(1, 16))
    assert values(doc, data, doc['meshes'][0]['primitives'][0]['indices']).ravel().tolist() == [0, 1, 2, 0, 2, 3]


@pytest.mark.parametrize('webp', [False, True])
def test_accepts_a_model_without_images(tmp_path, webp):
    model = Model()
    del model.doc['images'], model.doc['textures'], model.doc['samplers']
    model.doc['materials'] = [{'pbrMetallicRoughness': {'baseColorFactor': [1, 0, 0, 1]}}]
    doc, data, report, _ = deliver(model, tmp_path, webp=webp)
    assert doc['materials'] == model.doc['materials'] and report['images'] == []
    assert not {'images', 'textures', 'extensionsUsed', 'extensionsRequired'} & doc.keys()


@pytest.mark.parametrize('slot', ['metallicRoughnessTexture', 'normalTexture', 'occlusionTexture', 'emissiveTexture'])
def test_keeps_images_used_by_any_material_slot(tmp_path, slot):
    model = Model()
    other = np.random.default_rng(1).integers(0, 255, (32, 32, 3), np.uint8)
    material = model.doc['materials'][0]
    owner = material['pbrMetallicRoughness'] if slot == 'metallicRoughnessTexture' else material
    owner[slot] = {'index': model.texture(encoded(other))}
    # An unused image in front forces the kept references to be renumbered.
    model.doc['textures'].insert(0, {'source': 0})
    model.doc['images'].insert(0, {'bufferView': model.view(encoded(other)), 'mimeType': 'image/png'})
    for texture in model.doc['textures'][1:]:
        texture['source'] += 1
    base(model.doc)['index'] += 1
    owner[slot]['index'] += 1
    doc, data, report, _ = deliver(model, tmp_path)
    material = doc['materials'][0]
    owner = material['pbrMetallicRoughness'] if slot == 'metallicRoughnessTexture' else material
    np.testing.assert_array_equal(np.array(image(doc, data, base(doc))), model.pixels)
    np.testing.assert_array_equal(np.array(image(doc, data, owner[slot])), other)
    assert len(report['removed_images']) == 1


@pytest.mark.parametrize('highest, component', [(65534, 5123), (65535, 5125), (65536, 5125)])
def test_indices_become_16_bit_only_when_every_value_is_legal(tmp_path, highest, component):
    # 65535 restarts a primitive in 16-bit index data, so it is not a usable vertex number.
    model = Model(indices=(0, 1, highest), vertices=65537)
    doc, data, *_ = deliver(model, tmp_path)
    index = doc['meshes'][0]['primitives'][0]['indices']
    assert doc['accessors'][index]['componentType'] == component
    assert values(doc, data, index).ravel().tolist() == [0, 1, highest]


def test_narrowing_leaves_other_data_in_a_shared_view_alone(tmp_path):
    model = Model()
    primitive = model.doc['meshes'][0]['primitives'][0]
    shared = model.view(np.array([3, 2, 1, 0, 0, 0], '<u4').tobytes() + np.arange(12, dtype='<f4').tobytes())
    model.accessors[primitive['indices']].update(bufferView=shared)
    model.accessors[primitive['attributes']['POSITION']].update(bufferView=shared, byteOffset=24)
    doc, data, *_ = deliver(model, tmp_path)
    primitive = doc['meshes'][0]['primitives'][0]
    assert values(doc, data, primitive['indices']).ravel().tolist() == [3, 2, 1, 0, 0, 0]
    np.testing.assert_array_equal(values(doc, data, primitive['attributes']['POSITION']).ravel(), np.arange(12))


@pytest.mark.parametrize('alpha, mode', [(255, 'RGB'), (254, 'RGBA')])
def test_drops_alpha_only_when_it_is_fully_opaque(tmp_path, alpha, mode):
    pixels = np.random.default_rng(4).integers(0, 40, (64, 64, 4), np.uint8)
    pixels[..., 3] = 255
    pixels[5, 5, 3] = alpha
    doc, data, *_ = deliver(Model(pixels=pixels), tmp_path)
    result = image(doc, data, base(doc))
    assert result.mode == mode
    np.testing.assert_array_equal(np.array(result.convert('RGBA')), pixels)


def test_accepts_padding_after_an_image_and_keeps_the_smaller_encoding(tmp_path):
    pixels = np.zeros((64, 64, 3), np.uint8)
    model = Model(pixels=pixels)
    best = encoded(pixels, optimize=True)
    base(model.doc)['index'] = model.texture(best + b'\0\0')
    doc, data, *_ = deliver(model, tmp_path)
    view = doc['bufferViews'][doc['images'][0]['bufferView']]
    assert view['byteLength'] <= len(best)


def test_leaves_images_it_cannot_reproduce_exactly_untouched(tmp_path):
    model = Model()
    stream = io.BytesIO()
    Image.fromarray(model.pixels).save(stream, format='JPEG')
    base(model.doc)['index'] = model.texture(stream.getvalue(), 'image/jpeg')
    deep = io.BytesIO()
    Image.fromarray(np.arange(4096, dtype=np.uint16).reshape(64, 64)).save(deep, format='PNG')
    model.doc['materials'][0]['occlusionTexture'] = {'index': model.texture(deep.getvalue())}
    for webp in (False, True):
        doc, data, *_ = deliver(model, tmp_path, webp=webp, replace=True)
        for slot, payload in ((base(doc), stream), (doc['materials'][0]['occlusionTexture'], deep)):
            view = doc['bufferViews'][doc['images'][doc['textures'][slot['index']]['source']]['bufferView']]
            assert data[view['byteOffset']:view['byteOffset'] + view['byteLength']] == payload.getvalue()
        assert 'extensionsRequired' not in doc


def test_webp_copy_holds_the_same_pixels_and_declares_its_extension(tmp_path):
    model = Model()
    doc, data, report, _ = deliver(model, tmp_path, webp=True)
    assert doc['extensionsUsed'] == doc['extensionsRequired'] == ['EXT_texture_webp']
    assert 'source' not in doc['textures'][0] and doc['textures'][0]['sampler'] == 0
    assert doc['images'][0]['mimeType'] == 'image/webp'
    result = image(doc, data, base(doc))
    assert result.format == 'WEBP'
    np.testing.assert_array_equal(np.array(result.convert('RGB')), model.pixels)


@pytest.mark.parametrize('webp', [False, True])
def test_max_texture_averages_the_atlas_and_changes_nothing_else(tmp_path, webp):
    model = Model(pixels=np.random.default_rng(5).integers(0, 256, (64, 32, 3), np.uint8))
    model.texture(encoded(np.zeros((256, 256, 3), np.uint8)))  # unused, so it is dropped and not resized
    doc, data, report, _ = deliver(model, tmp_path, max_texture=16, webp=webp)
    blocks = model.pixels.reshape(16, 4, 8, 4, 3).mean((1, 3))
    np.testing.assert_allclose(np.array(image(doc, data, base(doc))).astype(float), blocks, atol=0.51)
    assert report['images_resized'] == [{'from': [32, 64], 'to': [8, 16]}]
    original = bytes(model.binary)
    old, new = model.doc['meshes'][0]['primitives'][0], doc['meshes'][0]['primitives'][0]
    for name in old['attributes']:
        np.testing.assert_array_equal(values(doc, data, new['attributes'][name]),
                                      values(model.doc, original, old['attributes'][name]))
    assert doc['nodes'] == model.doc['nodes'] and doc['materials'][0]['name'] == 'skin'


def test_max_texture_keeps_smaller_atlases_exact(tmp_path):
    model = Model()
    doc, data, report, _ = deliver(model, tmp_path, max_texture=64)
    np.testing.assert_array_equal(np.array(image(doc, data, base(doc))), model.pixels)
    assert report['images_resized'] == []


@pytest.mark.parametrize('case, message', [
    ('uneven', 'evenly'), ('normal_map', 'normal map'), ('jpeg', '8-bit'), ('shared_view', 'shared'), ('tiny', 'max_texture')])
def test_max_texture_refuses_what_it_cannot_average(tmp_path, case, message):
    model = Model(pixels=np.zeros((65, 65, 3), np.uint8) if case == 'uneven' else None)
    if case == 'normal_map':
        model.doc['materials'][0]['normalTexture'] = {'index': 0}
    if case == 'jpeg':
        stream = io.BytesIO()
        Image.fromarray(model.pixels).save(stream, format='JPEG')
        base(model.doc)['index'] = model.texture(stream.getvalue(), 'image/jpeg')
    if case == 'shared_view':
        model.accessors.append({'bufferView': model.doc['images'][0]['bufferView'], 'componentType': 5121,
                                'count': 4, 'type': 'SCALAR'})
    source, output = model.write(tmp_path / 'source.glb'), tmp_path / 'small.glb'
    with pytest.raises(ValueError, match=message):
        tool().deliver(source, output, max_texture=0 if case == 'tiny' else 32)
    assert not output.exists()


@pytest.mark.parametrize('case', ['extension', 'nested_extension', 'external_buffer', 'external_image',
                                  'two_buffers', 'sparse', 'bad_texture', 'bad_accessor', 'bad_view', 'view_bounds'])
def test_refuses_files_whose_references_it_cannot_follow(tmp_path, case):
    model = Model()
    doc = model.doc
    if case == 'extension': doc['extensionsUsed'] = ['VENDOR_unknown']
    if case == 'nested_extension': base(doc)['extensions'] = {'KHR_texture_transform': {}}
    if case == 'external_buffer': doc['buffers'][0]['uri'] = 'other.bin'
    if case == 'external_image': doc['images'][0] = {'uri': 'atlas.png'}
    if case == 'two_buffers': doc['buffers'].append({'byteLength': 4, 'uri': 'other.bin'})
    if case == 'sparse': doc['accessors'][0]['sparse'] = {'count': 1}
    if case == 'bad_texture': base(doc)['index'] = 5
    if case == 'bad_accessor': doc['meshes'][0]['primitives'][0]['attributes']['POSITION'] = -1
    if case == 'bad_view': doc['accessors'][0]['bufferView'] = 99
    if case == 'view_bounds': doc['bufferViews'][0]['byteLength'] = 10 ** 9
    source = model.write(tmp_path / 'source.glb')
    with pytest.raises(ValueError):
        tool().deliver(source, tmp_path / 'small.glb')
    assert not (tmp_path / 'small.glb').exists()


def test_data_in_extras_is_not_mistaken_for_an_extension(tmp_path):
    model = Model()
    model.doc['extras'] = {'extensions': {'note': 'free text'}}
    doc, *_ = deliver(model, tmp_path)
    assert doc['extras'] == model.doc['extras']


def test_never_replaces_the_source_or_an_existing_file_by_accident(tmp_path):
    source, taken = Model().write(tmp_path / 'source.glb'), tmp_path / 'taken.glb'
    taken.write_bytes(b'keep')
    with pytest.raises(FileExistsError):
        tool().deliver(source, taken)
    assert taken.read_bytes() == b'keep'
    with pytest.raises(ValueError, match='source'):
        tool().deliver(source, source, replace=True)
    tool().deliver(source, taken, replace=True)
    assert taken.read_bytes() != b'keep'


@pytest.mark.parametrize('replace', [False, True])
def test_a_copy_can_be_read_by_whoever_can_read_other_new_files(tmp_path, replace):
    """Temporary files are private to their owner. A web server still has to read the result."""
    ordinary = tmp_path / 'ordinary'
    ordinary.touch()
    *_, output = deliver(Model(), tmp_path, replace=replace)
    assert output.stat().st_mode == ordinary.stat().st_mode


def test_writes_nothing_when_the_copy_does_not_match_its_source(tmp_path, monkeypatch):
    model = Model()
    changed = model.pixels.copy()
    changed[0, 0, 0] ^= 1
    monkeypatch.setattr(tool(), '_encode', lambda pixels, webp: encoded(changed, optimize=True))
    source = model.write(tmp_path / 'source.glb')
    with pytest.raises(ValueError, match='differs'):
        tool().deliver(source, tmp_path / 'small.glb')
    assert not (tmp_path / 'small.glb').exists()


def test_delivering_a_delivery_copy_changes_nothing(tmp_path):
    doc, data, _, output = deliver(Model(), tmp_path)
    again = tmp_path / 'again.glb'
    tool().deliver(output, again)
    assert again.read_bytes() == output.read_bytes()
