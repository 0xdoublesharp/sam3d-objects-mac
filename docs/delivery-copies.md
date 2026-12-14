# Smaller copies for delivery

`tools/deliver_glb.py` writes a smaller copy of a finished GLB that holds exactly the same model. It runs on CPU, loads no inference model and never changes the source file.

```sh
.venv/bin/python tools/deliver_glb.py model.glb model-delivery.glb
.venv/bin/python tools/deliver_glb.py model.glb model-delivery.webp.glb --webp
.venv/bin/python tools/deliver_glb.py model.glb model-2k.glb --max-texture 2048
```

The plain copy works everywhere the source does. It

- leaves out data nothing refers to, such as the earlier atlas that `tools/rebake_texture.py` keeps,
- stores indices as 16-bit when every value is below 65535, and
- compresses the PNG harder, and drops its alpha channel when every pixel is opaque.

`--webp` stores the same pixels as lossless WebP. That is smaller again, but the file then requires `EXT_texture_webp`. Three.js, Blender and Godot read it. It also takes longer to decode than PNG, so use it where download size matters more than opening time. Keep the plain copy for everything else: one file holding both images would be larger than either.

`--max-texture` is the one option that changes the model. It averages any larger texture down by a whole factor, so `--max-texture 2048` turns a 4096-pixel atlas into a 2048-pixel one. Texture memory drops to a quarter in every viewer and game without needing any support from them. Geometry, UVs and clips stay exact. Normal maps, JPEG or 16-bit textures, and sizes that don't divide evenly are refused. Look closely at textures that were painted by hand, because averaging softens their finest detail.

Before writing, the tool reads its own result back and compares every vertex, index, skin, clip, material and pixel with the source, or with the averaged texture when `--max-texture` was used. If anything differs it writes nothing. JPEG, 16-bit and other images it can't reproduce exactly are copied as they are. Files that use glTF extensions, sparse accessors, or external buffers or images are refused, because they can hold references the tool doesn't know how to follow.

Existing outputs are refused unless `--replace` is given, and the source path is always refused. The printed JSON lists the sizes, SHA-256 of both files, and every image that was left out.

Keep the original exports and rebakes. A delivery copy is for shipping, not for further editing.
