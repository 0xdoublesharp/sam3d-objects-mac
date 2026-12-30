# Performance behavior and qualification

## Integrated CPU changes

Native CPU sparse indexing and CPU memory-mapped checkpoint loading avoid GPU
allocation during load. CPU mesh extraction uses exact integer row keys instead
of repeated general row sorting. Spherical occupancy closing and conservative
shell bands reduce repair work while retaining the production geometry gates.
These changes preserve mesh order and strict geometry/fidelity validation.

Native submanifold layers share neighbor maps through the sparse tensor's spatial
cache. Kernel shape, device, and coordinate values/order are checked before reuse.
Fresh tensor chains retain the per-module fallback. This avoids duplicate map
builds across layers; coordinate readback and value validation still run.

Fresh source-only exports may reuse an in-memory geometry certificate after the
known export axis rotation. Reloaded oriented geometry must match exactly after
UV seam deduplication and triangle normalization. Reversed winding and duplicate
faces remain distinct. Finite geometry, indices, winding and UV checks still run.
Changed geometry and existing files use full validation. Certificates are not
persisted or trusted from metadata.

## Headless generation startup

Notebook plotting, Gradio UI, and scene-composition dependencies load when their
corresponding visualization helper is called. Command-line inference imports its
core image and model dependencies directly.

## Generation attention cache

Eligible attention layers cache immutable conditioning K/V within one pipeline
run. The cache never crosses runs and is bypassed for unsupported inputs.
`SAM3D_ATTENTION_CACHE=0` disables it. Both conditioning branches reuse K/V
only. Every query, attention operation and output projection runs afresh,
including single-token conditioning and non-finite queries. These changes do not change sampler seeds, steps or generation
profiles.

## Fused attention on Apple GPUs

PyTorch compiles a Metal attention kernel adapted from Apple's MLX under the
MIT license. The kernel handles half-precision MPS inference with 64-wide heads,
matching batch and head counts, and matching key and value shapes. Other inputs
keep the existing implementation. If compilation fails, the engine logs a
warning once and uses the chunked loop for the rest of the process.

Set `SAM3D_MPS_FUSED_ATTN=0` to use the loop when reproducing an older seed.
The generation cache accounts for both the setting and the Metal source.
Rounding can change which voxels survive shape sampling and which random
values reach them during detail sampling. A seed that previously gave a good
model can produce different features or fail the strict export checks.

On an M2 Max, generating a detailed GLB was 2.43× faster on one image at
10 steps per stage. This includes CPU export improvements and averages
two uncached runs per version. Across 14 fresh seeds on two other images,
each attention method passed 7 strict exports. Five seeds passed with both,
two only with the kernel and two only with the loop. A gap in one sample's
lip also appeared with full-precision attention. Holding both voxels and
detail noise fixed produced an intact lip with all three methods.

## Interrupted GPU work

If the generation log contains `command buffer exited with error status`,
discard that run and repeat with `SAM3D_STAGE_CACHE=0`. An interrupted Metal
operation can leave finite, incorrect values that pass the usual checks.

Sparse tensor layout now counts rows on the CPU. Thousands of voxels can
update a single counter, which stalled the GPU in earlier runs. The change
removes that source of interruptions. Keep mesh decoding on the CPU on
Apple Silicon.

## UV layouts for detailed meshes

Above 40,000 triangles, the exporter charts sections in parallel and packs
them in one atlas. Rebuilding a detailed mesh can change UVs and split
vertices differently. Keep the original GLB with its textures and rig.
Rebake or rebind against the new mesh before using it as a replacement.

## Distilled shape sampling (opt-in)

`SAM3D_DISTILLED_SHAPE=1` samples the shape with the four-step distilled mode SAM 3D
was released with. That is 4 model evaluations instead of 18 at the Low setting. The
quality setting still controls the detail stage.

It changes the result. Five objects at one seed each passed the strict mesh checks as
often as the standard setting, four out of five. By eye, one shape was better, one
was worse and three were about equal. Hidden areas came out differently. That is too
small a sample to make it the default.

The setting is part of the generation cache key.

## Folder overlap

The full `./run.sh` folder flow automatically overlaps one fresh generator and
one CPU exporter for direct Gaussian textures on hosts with at least 64 GiB RAM
and 32 GiB currently available, with surface repair enabled. Disabling repair
selects serial because legacy hole cleanup can use the accelerator. Unknown
memory and explicit MPS/CUDA export settings fall back to serial. A completed-generation queue holds at most one
item. A new overlap is suspended under low available memory; export drains and
the next item runs serially without a memory wait inside the scheduler.

Use `SAM3D_PIPELINED_BATCH=0 ./run.sh` to select serial. Standalone `cli.py` is
unchanged: it generates splats and latents without export. Other texture modes
retain the serial flow and their existing device settings.

Overlapping export forces `SAM3D_EXPORT_DEVICE=cpu` and
`SAM3D_MESH_DECODE_DEVICE=cpu`. It defaults to two PyTorch and BLAS threads, one
PyTorch interop thread, and two Gaussian KD-tree workers. Explicit
`SAM3D_EXPORT_THREADS`, `SAM3D_EXPORT_INTEROP_THREADS`, and
`SAM3D_GAUSSIAN_KD_WORKERS` are honored during overlap as well as standalone
export. During overlap, the exporter thread budget also configures its BLAS and
OpenMP pools. The generation child's environment is preserved.

For example, `SAM3D_EXPORT_THREADS=4 ./run.sh` selects four exporter threads.
Measure both standalone and overlapping runs when choosing a budget. More
threads can compete with generation and do not guarantee faster batches. The
thread settings require positive integers; KD workers also accepts `-1`.
Normal repair-distance threads retain their existing budget.

Profiles, source-only/complete output, texture settings and game targets are
inherited. Failure records preserve successful generation files. Failed items
are logged and later items continue; the runner returns failure if any stage
failed. Ctrl-C terminates and reaps both child process groups. Run-specific export
markers prevent the shell from duplicating an export.

## Native CPU benchmarks

The scripts in benchmarks/benchmark_native_indexing.py and
benchmarks/benchmark_cached_sparse_decode.py default to a pinned, reachable
pre-indexing implementation from this branch. Use --base to compare another
compatible Git revision. Both compare outputs exactly. Kernel timings and
saved-latent CPU decode timings do not measure end-to-end generation.

## Experimental paths and timing limits

On Apple Silicon with the pinned PyTorch 2.12.0 runtime, the mesh export CLI
uses blocked CPU attention for eligible float32 inference windows. It skips
fully masked key ranges while preserving the 512-key reduction boundaries.
Set `SAM3D_CPU_WINDOW_ATTENTION=legacy` to use the original dense mask. Other
runtimes default to the original path.

Set `SAM3D_CPU_WINDOW_ATTENTION=segmented` to compute each CPU window
independently and avoid allocating the full attention mask. This option can
reduce memory use and decode time. Rounding differences can change triangle
diagonals in the decoded mesh, so leave it off when reproducing an export.

Full MPS mesh
upsampling is not enabled by these changes. MPS generation chunk sizing remains
configurable and model residency is not introduced.

Stage speedups do not imply full-pipeline speedups. Earlier extraction, repair,
and batch prototype measurements do not establish production runtime guarantees.
A single matched CPU sampler pair showed an exact-output improvement, but broader
inputs and complete exports still require separate qualification. Machine-specific
commands, raw timings, generated files and runtime parity reports belong in local
evaluation artifacts rather than maintained product documentation.
