"""Write a smaller delivery copy of a SAM GLB that holds exactly the same model, on CPU.

Data that nothing refers to is left out, 32-bit indices become 16-bit where every value
fits, and PNG pixels are compressed harder. --webp stores the same pixels as lossless WebP,
which is smaller again but needs a reader with EXT_texture_webp. --max-texture is the one
option that changes the model: it averages larger textures down. The source never changes.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.rebake_texture import _atomic_write, _integer, _referenced, pack_glb, parse_glb

WEBP = 'EXT_texture_webp'
DTYPES = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
WIDTHS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}


def _texture_slots(document):
    """Every place a core glTF material can refer to a texture."""
    for material in document.get('materials', []):
        surface = material.get('pbrMetallicRoughness', {})
        for owner, name in ((surface, 'baseColorTexture'), (surface, 'metallicRoughnessTexture'),
                            (material, 'normalTexture'), (material, 'occlusionTexture'),
                            (material, 'emissiveTexture')):
            if name in owner:
                yield owner[name], 'index'


def _image_slots(document):
    for texture in document.get('textures', []):
        owner = texture.get('extensions', {}).get(WEBP, texture)
        if 'source' in owner:
            yield owner, 'source'


def _index_slots(document):
    for mesh in document.get('meshes', []):
        for primitive in mesh['primitives']:
            if 'indices' in primitive:
                yield primitive, 'indices'


def _value_slots(document):
    """Every place that can refer to an accessor, apart from indices."""
    for mesh in document.get('meshes', []):
        for primitive in mesh['primitives']:
            for attributes in (primitive['attributes'], *primitive.get('targets', [])):
                for name in attributes:
                    yield attributes, name
    for skin in document.get('skins', []):
        if 'inverseBindMatrices' in skin:
            yield skin, 'inverseBindMatrices'
    for animation in document.get('animations', []):
        for sampler in animation['samplers']:
            yield sampler, 'input'
            yield sampler, 'output'


def _view_slots(document):
    for owner in (*document.get('accessors', []), *document.get('images', [])):
        yield owner, 'bufferView'


def _has_extensions(value):
    if isinstance(value, list):
        return any(map(_has_extensions, value))
    return isinstance(value, dict) and any(
        key.startswith('extensions') or key != 'extras' and _has_extensions(item)
        for key, item in value.items())


def _payloads(document, binary):
    """The bytes of each buffer view."""
    if len(document['buffers']) != 1 or 'uri' in document['buffers'][0]:
        raise ValueError('External buffers are unsupported')
    if any('uri' in image for image in document.get('images', [])):
        raise ValueError('External images are unsupported')
    length = _integer(document['buffers'][0]['byteLength'], 'buffer byteLength', 1)
    payloads = []
    for view in document['bufferViews']:
        start = _integer(view.get('byteOffset', 0), 'bufferView byteOffset')
        end = start + _integer(view['byteLength'], 'bufferView byteLength', 1)
        if view['buffer'] != 0 or end > min(length, len(binary)):
            raise ValueError('Invalid buffer view')
        payloads.append(binary[start:end])
    return payloads


def _values(document, payloads, index):
    accessor = _referenced(document['accessors'], index, 'accessor reference')
    if 'sparse' in accessor:
        raise ValueError('Sparse accessors are unsupported')
    payload = _referenced(payloads, accessor['bufferView'], 'bufferView reference')
    dtype, width = np.dtype(DTYPES[accessor['componentType']]), WIDTHS[accessor['type']]
    if accessor['type'].startswith('MAT') and dtype.itemsize != 4:
        raise ValueError('Padded matrix accessors are unsupported')
    stride = document['bufferViews'][accessor['bufferView']].get('byteStride', width * dtype.itemsize)
    return np.ndarray((_integer(accessor['count'], 'accessor count', 1), width), dtype, payload,
                      _integer(accessor.get('byteOffset', 0), 'accessor byteOffset'), (stride, dtype.itemsize))


def _pixels(payload):
    """RGBA pixels, or None for an image that another encoding might not reproduce."""
    with Image.open(io.BytesIO(payload)) as image:
        exact = image.format == 'WEBP' or (
            image.format == 'PNG' and payload[24] == 8 and 'transparency' not in image.info)
        return np.asarray(image.convert('RGBA')) if exact and image.mode in ('RGB', 'RGBA') else None


def _encode(pixels, webp):
    stream = io.BytesIO()
    if (pixels[..., 3] == 255).all():
        pixels = pixels[..., :3]
    if webp:
        # The slowest setting takes about five times as long to save another 2 to 5 percent.
        Image.fromarray(pixels).save(stream, format='WEBP', lossless=True, quality=75, method=5, exact=True)
    else:
        Image.fromarray(pixels).save(stream, format='PNG', optimize=True)
    return stream.getvalue()


def _average_textures(document, payloads, limit):
    """Average blocks of each used texture until it fits in `limit` pixels a side."""
    if not isinstance(limit, int) or limit < 1:
        raise ValueError('max_texture must be a positive integer')

    def sources(slots):
        return {_referenced(document.get('textures', []), slot['index'], 'texture reference').get('source')
                for slot in slots} - {None}

    used = sources(slot for slot, _ in _texture_slots(document))
    normal_maps = sources(material['normalTexture'] for material in document.get('materials', [])
                          if 'normalTexture' in material)
    views = [owner[name] for owner, name in _view_slots(document)]
    resized = []
    for index in sorted(used):
        view = _referenced(document['images'], index, 'image reference')['bufferView']
        with Image.open(io.BytesIO(_referenced(payloads, view, 'bufferView reference'))) as image:
            size = image.size
        factor = -(-max(size) // limit)
        if factor == 1:
            continue
        pixels = _pixels(payloads[view])
        if index in normal_maps:
            raise ValueError('Averaging a normal map would change its shading')
        if pixels is None:
            raise ValueError('Only 8-bit PNG and WebP textures can be resized')
        if any(side % factor for side in size):
            raise ValueError(f'A {size[0]} x {size[1]} texture does not divide evenly by {factor}')
        if views.count(view) > 1:
            raise ValueError('A texture shared with other data cannot be resized')
        stream = io.BytesIO()
        Image.fromarray(pixels).reduce(factor).save(stream, format='PNG', compress_level=1)
        payloads[view] = stream.getvalue()
        resized.append({'from': list(size), 'to': [side // factor for side in size]})
    return resized


def _content(document, payloads):
    """The document with every data reference replaced by what it points to.

    Files with equal content hold the same model, however they number and encode it.
    """
    def digest(array):
        return array.shape, hashlib.sha256(array.tobytes()).hexdigest()

    def accessor(index, *encoding):
        values = _values(document, payloads, index)
        kept = {key: value for key, value in document['accessors'][index].items()
                if key not in ('bufferView', 'byteOffset', *encoding)}
        return kept, digest(values.astype('<u4') if encoding else values)

    def picture(index):
        image = _referenced(document['images'], index, 'image reference')
        payload = _referenced(payloads, image['bufferView'], 'bufferView reference')
        pixels = _pixels(payload)
        return ({key: value for key, value in image.items() if key not in ('bufferView', 'mimeType')},
                digest(np.frombuffer(payload, np.uint8) if pixels is None else pixels))

    result = copy.deepcopy(document)
    for owner, name in _image_slots(result):
        owner[name] = picture(owner[name])
    for texture in result.get('textures', []):
        texture.update(texture.pop('extensions', {}).get(WEBP, {}))
    for owner, name in _texture_slots(result):
        owner[name] = _referenced(result['textures'], owner[name], 'texture reference')
    for owner, name in _value_slots(result):
        owner[name] = accessor(owner[name])
    for owner, name in _index_slots(result):
        owner[name] = accessor(owner[name], 'componentType')
    for name in ('accessors', 'bufferViews', 'images', 'textures', 'extensionsUsed', 'extensionsRequired'):
        result.pop(name, None)
    result['buffers'][0].pop('byteLength')
    return result


def _prune(document, name, slots):
    """Keep the referenced entries of one list, renumber them and return their old numbers."""
    items, slots = document.get(name, []), list(slots)
    for owner, key in slots:
        _referenced(items, owner[key], f'{name} reference')
    kept = sorted({owner[key] for owner, key in slots})
    number = {old: new for new, old in enumerate(kept)}
    for owner, key in slots:
        owner[key] = number[owner[key]]
    document[name] = [items[index] for index in kept]
    if not kept:
        del document[name]
    return kept


def _narrow_indices(document, payloads):
    narrowed = 0
    shared = {owner[name] for owner, name in _value_slots(document)}
    for index in sorted({owner[name] for owner, name in _index_slots(document)} - shared):
        accessor = document['accessors'][index]
        values = _values(document, payloads, index)
        # 65535 restarts a primitive in 16-bit index data, so it is not a usable vertex number.
        if accessor['componentType'] == 5125 and values.max() < 65535:
            view = document['bufferViews'][accessor['bufferView']]
            document['bufferViews'].append(
                {key: value for key, value in view.items() if key not in ('byteOffset', 'byteLength')})
            accessor.update(bufferView=len(payloads), componentType=5123)
            accessor.pop('byteOffset', None)
            payloads.append(values.astype('<u2').tobytes())
            narrowed += 1
    return narrowed


def _compress_images(document, payloads, webp):
    report, converted = [], set()
    for index, image in enumerate(document.get('images', [])):
        view = image['bufferView']
        payload, pixels = payloads[view], _pixels(payloads[view])
        best = payload
        if pixels is not None:
            # Exporters may count alignment padding as part of the image.
            best = min(payload[:payload.rindex(b'IEND') + 8], _encode(pixels, False), key=len)
            if webp:
                best = min(best, _encode(pixels, True), key=len)
            if best[:4] == b'RIFF':
                image['mimeType'] = 'image/webp'
                converted.add(index)
            payloads[view] = best
        with Image.open(io.BytesIO(best)) as opened:
            report.append({'format': opened.format, 'width': opened.width, 'height': opened.height,
                           'bytes': len(best)})
    for texture in document.get('textures', []):
        if texture.get('source') in converted:
            texture['extensions'] = {WEBP: {'source': texture.pop('source')}}
    if converted:
        # There is no PNG fallback inside, because holding both images would cost more than it saves.
        document['extensionsUsed'] = document['extensionsRequired'] = [WEBP]
    return report


def _repack(document, payloads, webp):
    document, payloads = copy.deepcopy(document), list(payloads)
    pictures = [(image, payloads[image['bufferView']]) for image in document.get('images', [])]
    _prune(document, 'textures', _texture_slots(document))
    kept = set(_prune(document, 'images', _image_slots(document)))
    removed = []
    for index, (image, payload) in enumerate(pictures):
        if index not in kept:
            with Image.open(io.BytesIO(payload)) as opened:
                removed.append({'name': image.get('name'), 'width': opened.width, 'height': opened.height,
                                'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()})
    narrowed = _narrow_indices(document, payloads)
    images = _compress_images(document, payloads, webp)
    _prune(document, 'accessors', (*_value_slots(document), *_index_slots(document)))
    payloads = [payloads[index] for index in _prune(document, 'bufferViews', _view_slots(document))]
    binary = bytearray()
    for view, payload in zip(document['bufferViews'], payloads):
        binary.extend(b'\0' * (-len(binary) % 4))
        view.update(byteOffset=len(binary), byteLength=len(payload))
        binary.extend(payload)
    document['buffers'][0]['byteLength'] = len(binary)
    return pack_glb(document, binary), {'removed_images': removed, 'indices_narrowed': narrowed, 'images': images}


def deliver(source_glb, output_glb, *, webp=False, max_texture=None, replace=False):
    start = time.perf_counter()
    source, output = Path(source_glb), Path(output_glb)
    if output.resolve() == source.resolve():
        raise ValueError('The output cannot replace its source')
    if output.is_symlink():
        raise ValueError('Output symlinks are unsupported')
    if output.exists() and not replace:
        raise FileExistsError(f'{output} exists; use --replace explicitly')
    original = source.read_bytes()
    document, binary = parse_glb(original)
    if _has_extensions(document):
        raise ValueError('glTF extensions are unsupported; start from the original export')
    try:
        payloads = _payloads(document, binary)
        resized = [] if max_texture is None else _average_textures(document, payloads, max_texture)
        expected = _content(document, payloads)
        result, changes = _repack(document, payloads, webp)
        written, written_binary = parse_glb(result)
        if _content(written, _payloads(written, written_binary)) != expected:
            raise ValueError('The delivery copy differs from its source, so nothing was written')
    except (KeyError, IndexError, TypeError, AttributeError, OSError) as exc:
        raise ValueError('Unsupported or malformed GLB') from exc
    _atomic_write(output, result, replace)
    return {'source_glb': str(source.resolve()), 'output_glb': str(output.resolve()),
            'source_bytes': len(original), 'output_bytes': len(result),
            'saved_fraction': round(1 - len(result) / len(original), 4),
            'source_sha256': hashlib.sha256(original).hexdigest(),
            'output_sha256': hashlib.sha256(result).hexdigest(),
            'images_resized': resized, **changes, 'seconds': round(time.perf_counter() - start, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_glb', type=Path)
    parser.add_argument('output_glb', type=Path)
    parser.add_argument('--webp', action='store_true',
                        help='Store the same pixels as lossless WebP. Keep the PNG copy for other readers')
    parser.add_argument('--max-texture', type=int, metavar='PIXELS',
                        help='Average larger textures down to at most this size. This changes the texture')
    parser.add_argument('--replace', action='store_true')
    args = parser.parse_args()
    try:
        report = deliver(args.source_glb, args.output_glb, webp=args.webp,
                         max_texture=args.max_texture, replace=args.replace)
    except (ValueError, FileExistsError) as exc:
        parser.exit(2, f'error: {exc}\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
