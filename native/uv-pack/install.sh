#!/bin/bash
# Build inside the local compute slot. Install only in this engine's virtualenv.
set -euo pipefail
cd "$(dirname "$0")"
python3 -B -c 'import os; assert os.path.ismount("/Volumes/Scratch"), "Scratch is not mounted"'
if [[ -z "${COMPUTE_SLOT:-}" ]]; then
    exec compute run --class moderate --where local --workload uv-pack -- bash ./install.sh
fi
export PYO3_PYTHON="$PWD/../../.venv/bin/python" CARGO_INCREMENTAL=0
if ! command -v cargo-steward >/dev/null; then
    export CARGO_TARGET_DIR="/Volumes/Scratch/sam-3d/cargo/uv-pack"
    export TMPDIR="/Volumes/Scratch/sam-3d/tmp/uv-pack"
    mkdir -p "$TMPDIR"
fi
lib=lib_sam3d_uv_pack.so
args=()
if [[ $(uname) == Darwin ]]; then
    lib=lib_sam3d_uv_pack.dylib
    args=(-C link-arg=-undefined -C link-arg=dynamic_lookup)
fi
cargo rustc --locked --release --features extension -j "${COMPUTE_JOBS:-2}" -- "${args[@]}"
target=$(cargo metadata --locked --no-deps --format-version 1 | "$PYO3_PYTHON" -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')
dest=$("$PYO3_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("platlib") + "/_sam3d_uv_pack" + sysconfig.get_config_var("EXT_SUFFIX"))')
install -m 755 "$target/release/$lib" "$dest.new.$$"
mv -f "$dest.new.$$" "$dest"
"$PYO3_PYTHON" -c 'from _sam3d_uv_pack import rasterize; print("Installed", rasterize)'
