#!/usr/bin/env bash
# Stage the real-image sets of the image_joint suite on /arc, once.
#
# Runs on one headless CANFAR session (scripts/canfar_launch_release.sh stage_images,
# or by hand: canfar create headless astroai/base:latest --cpu 4 --memory 16 --
# bash <this script on /arc>). Every file comes from its primary source and is
# checked (Zenodo md5, or the .npy header for CAMELS); nothing synthetic is ever
# written. Idempotent: files already present and verified are kept.
#
#   camels_cmd/  CAMELS Multifield Dataset, IllustrisTNG LH, Mtot 2D maps (z=0):
#                Maps_Mtot_IllustrisTNG_LH_z=0.00.npy (15000 x 256 x 256 float32, 3.66 GiB)
#                params_LH_IllustrisTNG.txt (1000 x 6: Omega_m sigma_8 A_SN1 A_AGN1 A_SN2 A_AGN2)
#                Villaescusa-Navarro et al. 2022 (arXiv 2109.10915). No explicit data
#                licence (the MIT text on the docs covers the software); cite the paper.
#   gz_decals/   Galaxy Zoo DECaLS GZD-5 volunteer votes (Zenodo 10.5281/zenodo.4573248,
#                CC-BY-4.0): gz_decals_volunteers_5.parquet + gz_decals_dr5_png_part1.zip
#                (27.8 GB, 424x424 PNG), then images_128.npy (N x 3 x 128 x 128 uint8,
#                full frame resampled with Lanczos) and catalog_128.{parquet,csv} (same row order;
#                the harness reads the CSV: its environment has no parquet engine)
#                for the galaxies of part 1 that are in the GZD-5 catalogue.
#   galaxiesml/  GalaxiesML v6.1 (Zenodo 10.5281/zenodo.13878122, CC-BY-4.0): the three
#                5x64x64 HDF5 splits (23.7 GB) and the three catalogue CSVs, plus
#                manifest.json with the HDF5 keys and the missing/sentinel rate per column.
#
# STAGE_WHAT=camels,gz_decals,galaxiesml (default: all three, downloaded in parallel).
set -uo pipefail
ARC_PROJ="${ARC_PROJ:-/arc/projects/astroai/torchregress/harness}"
STAGED="${STAGED:-$ARC_PROJ/datasets/staged}"
mkdir -p "$STAGED/camels_cmd" "$STAGED/gz_decals" "$STAGED/galaxiesml"
exec > >(tee -a "$STAGED/stage_image_joint.log") 2>&1
WHAT=",${STAGE_WHAT:-camels,gz_decals,galaxiesml},"
log() { echo "[$(date +%H:%M:%S)] [stage-img] $*"; }

export PYTHONNOUSERSITE=1
unset PYTHONPATH
VENV="${STAGE_VENV:-/scratch/stage-img-venv}"
python3 -m venv "$VENV" || { log "FATAL: python3 -m venv failed"; exit 2; }
"$VENV/bin/python" -m pip install -q --upgrade pip numpy pandas pyarrow pillow h5py \
  || { log "FATAL: pip install failed"; exit 3; }
PY="$VENV/bin/python -I"

ZEN_GZ="https://zenodo.org/api/records/4573248/files"
ZEN_GML="https://zenodo.org/api/records/13878122/files"
CMD_URL="https://users.flatironinstitute.org/~fvillaescusa/priv/DEPnzxoWlaTQ6CjrXqsm0vYi8L7Jy/CMD/2D_maps/data/IllustrisTNG"

md5_ok() { # <file> <md5>
  [ -s "$1" ] && [ "$(md5sum "$1" | cut -d' ' -f1)" = "$2" ]
}

fetch() { # <url> <dest> <md5 or -> [size]: resumable download, verified before it is kept
  # curl's own --retry restarts a broken transfer from zero (seen on Zenodo at ~3 GB);
  # this loop resumes with -C - from the bytes already written instead.
  local url="$1" dest="$2" md5="$3" size="${4:-}" tries=0 have
  if [ "$md5" != "-" ] && md5_ok "$dest" "$md5"; then log "present: $dest"; return 0; fi
  if [ "$md5" = "-" ] && [ -s "$dest" ]; then log "present: $dest"; return 0; fi
  log "fetch $(basename "$dest")"
  while [ "$tries" -lt "${FETCH_TRIES:-400}" ]; do
    tries=$((tries + 1))
    have=$(stat -c %s "$dest.part" 2>/dev/null || echo 0)
    [ -n "$size" ] && [ "$have" -ge "$size" ] && break
    if curl -fL -sS -C - --connect-timeout 60 --speed-time 120 --speed-limit 20000 \
      -o "$dest.part" "$url"; then
      [ -z "$size" ] && break
      [ "$(stat -c %s "$dest.part")" -ge "$size" ] && break
    fi
    log "$(basename "$dest"): transfer broke at $(stat -c %s "$dest.part" 2>/dev/null || echo 0) bytes; resuming in 30s"
    sleep 30
  done
  if [ -n "$size" ] && [ "$(stat -c %s "$dest.part" 2>/dev/null || echo 0)" != "$size" ]; then
    log "FAILED: $(basename "$dest") has $(stat -c %s "$dest.part" 2>/dev/null) of $size bytes"
    return 1
  fi
  if [ "$md5" != "-" ] && ! md5_ok "$dest.part" "$md5"; then
    log "FAILED: checksum mismatch on $(basename "$dest") (partial file removed)"
    rm -f "$dest.part"
    return 1
  fi
  mv -f "$dest.part" "$dest"
  log "ok: $(basename "$dest") ($(stat -c %s "$dest") bytes)"
}

stage_camels() {
  local d="$STAGED/camels_cmd" rc=0
  fetch "$CMD_URL/params_LH_IllustrisTNG.txt" "$d/params_LH_IllustrisTNG.txt" - || rc=1
  fetch "$CMD_URL/Maps_Mtot_IllustrisTNG_LH_z=0.00.npy" "$d/Maps_Mtot_IllustrisTNG_LH_z=0.00.npy" - || rc=1
  [ $rc = 0 ] || return 1
  # No published checksum: the .npy header and the exact byte count stand in for one.
  $PY - "$d" <<'PY' || return 1
import json, sys, numpy as np
from pathlib import Path
d = Path(sys.argv[1])
maps = np.load(d / "Maps_Mtot_IllustrisTNG_LH_z=0.00.npy", mmap_mode="r")
assert maps.shape == (15000, 256, 256) and maps.dtype == np.float32, (maps.shape, maps.dtype)
assert maps.offset + maps.nbytes == (d / "Maps_Mtot_IllustrisTNG_LH_z=0.00.npy").stat().st_size
params = np.loadtxt(d / "params_LH_IllustrisTNG.txt")
assert params.shape == (1000, 6), params.shape
sample = np.asarray(maps[::997])
assert np.isfinite(sample).all() and (sample > 0).all()
json.dump({
    "source": "CAMELS Multifield Dataset (Villaescusa-Navarro et al. 2022, arXiv 2109.10915)",
    "url": "https://users.flatironinstitute.org/~fvillaescusa/priv/DEPnzxoWlaTQ6CjrXqsm0vYi8L7Jy/CMD/2D_maps/data/IllustrisTNG/",
    "licence": "none stated for the data (MIT text on the docs covers the software); cite the paper",
    "maps_shape": list(maps.shape), "params_shape": list(params.shape),
    "params_columns": ["Omega_m", "sigma_8", "A_SN1", "A_AGN1", "A_SN2", "A_AGN2"],
    "maps_per_simulation": 15,
    "params_min": params.min(0).tolist(), "params_max": params.max(0).tolist(),
}, open(d / "manifest.json", "w"), indent=1)
print("camels manifest written")
PY
}

stage_gz_decals() {
  local d="$STAGED/gz_decals" rc=0
  fetch "$ZEN_GZ/schema.md/content" "$d/schema.md" d23668017178201416730e6e7c0e768d 4803 || rc=1
  fetch "$ZEN_GZ/gz_decals_volunteers_5.parquet/content" "$d/gz_decals_volunteers_5.parquet" \
    364d0b598b7d2958553350c5ce0ffc14 40528939 || rc=1
  fetch "$ZEN_GZ/gz_decals_dr5_png_part1.zip/content" "$d/gz_decals_dr5_png_part1.zip" \
    f80e2a847cc7b1b3b6015e5214e368da 27789905885 || rc=1
  [ $rc = 0 ] || return 1
  if [ -s "$d/images_128.npy" ] && [ -s "$d/catalog_128.parquet" ]; then
    [ -s "$d/catalog_128.csv" ] || $PY -c "import sys, pandas as pd; pd.read_parquet(sys.argv[1]).to_csv(sys.argv[2], index=False)" \
      "$d/catalog_128.parquet" "$d/catalog_128.csv" || return 1
    log "present: gz_decals 128px"; return 0
  fi
  $PY - "$d" <<'PY' || return 1
# Resample the part-1 PNGs that are in the GZD-5 catalogue to 128 px, read straight
# from the zip (no extraction: tens of thousands of small files are slow on /arc).
import io, json, os, sys, zipfile
import multiprocessing as mp
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

d = Path(sys.argv[1])
ZIP = d / "gz_decals_dr5_png_part1.zip"
S = 128
cat = pd.read_parquet(d / "gz_decals_volunteers_5.parquet")
cat["_base"] = cat["png_loc"].map(os.path.basename)
by_base = dict(zip(cat["_base"], range(len(cat))))
with zipfile.ZipFile(ZIP) as z:
    members = [m for m in z.namelist() if m.lower().endswith(".png")]
hits = [(m, by_base[os.path.basename(m)]) for m in members if os.path.basename(m) in by_base]
print(f"part1: {len(members)} PNGs, {len(hits)} in the GZD-5 catalogue", flush=True)
_z = None
def _load(m):
    global _z
    if _z is None:
        _z = zipfile.ZipFile(ZIP)
    with Image.open(io.BytesIO(_z.read(m))) as im:
        a = np.asarray(im.convert("RGB").resize((S, S), Image.LANCZOS), dtype=np.uint8)
    return a.transpose(2, 0, 1)
tmp = d / "images_128.npy.part"
out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(hits), 3, S, S))
# fork: _load lives in a stdin script, which spawn/forkserver workers cannot import.
with mp.get_context("fork").Pool(int(os.environ.get("STAGE_WORKERS", "4"))) as pool:
    for i, a in enumerate(pool.imap(_load, [m for m, _ in hits], chunksize=64)):
        out[i] = a
        if i % 10000 == 0:
            print(f"  {i}/{len(hits)}", flush=True)
out.flush(); del out
sub = cat.iloc[[r for _, r in hits]].drop(columns="_base").reset_index(drop=True)
sub.to_parquet(d / "catalog_128.parquet")
sub.to_csv(d / "catalog_128.csv", index=False)
os.replace(tmp, d / "images_128.npy")
json.dump({
    "source": "Galaxy Zoo DECaLS (Walmsley et al. 2022, MNRAS 509, 3966), Zenodo 10.5281/zenodo.4573248 v0.0.2",
    "licence": "CC-BY-4.0",
    "files": ["gz_decals_volunteers_5.parquet", "gz_decals_dr5_png_part1.zip"],
    "n_catalogue": int(len(cat)), "n_png_part1": len(members), "n_staged": len(hits),
    "image": "424x424 RGB PNG resampled to 128x128 (PIL Lanczos), uint8, channels first",
}, open(d / "manifest.json", "w"), indent=1)
print("gz_decals staged", flush=True)
PY
}

stage_galaxiesml() {
  local d="$STAGED/galaxiesml" rc=0 f
  fetch "$ZEN_GML/README.md/content" "$d/README.md" 114821b099a42b98cecb5d9a93e55d07 11989 || rc=1
  while read -r f m n; do
    fetch "$ZEN_GML/$f/content" "$d/$f" "$m" "$n" || rc=1
  done <<'EOF'
5x127x127_training_with_morphology.csv 68fb00706478c4488000deb2862d3f04 133918870
5x127x127_validation_with_morphology.csv 65e3db7005e153ad8653da81ae96a1f9 26791204
5x127x127_testing_with_morphology.csv 7f917c8b805483dffad5f4c16b93e2e3 26783895
5x64x64_testing_with_morphology.hdf5 a63d80990a9cfacde1fbb9562c6830c9 3385955482
5x64x64_validation_with_morphology.hdf5 95154a37d2b1ea4a51182ec8ef4e5a19 3385955482
5x64x64_training_with_morphology.hdf5 866a5494adefc700b637785b69917bd7 16929883345
EOF
  [ $rc = 0 ] || return 1
  $PY - "$d" <<'PY' || return 1
# Record the real HDF5 keys and how often each catalogue column is missing or a
# sentinel, so the loader's target choice rests on the staged files.
import json, sys
from pathlib import Path
import h5py, numpy as np, pandas as pd
d = Path(sys.argv[1])
man = {"source": "GalaxiesML v6.1 (Do et al. 2024, arXiv 2410.00271), Zenodo 10.5281/zenodo.13878122",
       "licence": "CC-BY-4.0", "hdf5": {}, "columns": {}}
for split in ("training", "validation", "testing"):
    with h5py.File(d / f"5x64x64_{split}_with_morphology.hdf5", "r") as f:
        man["hdf5"][split] = {k: [list(f[k].shape), str(f[k].dtype)] for k in f.keys()}
df = pd.read_csv(d / "5x127x127_testing_with_morphology.csv")
for c in df.columns:
    v = pd.to_numeric(df[c], errors="coerce")
    if v.notna().sum() == 0:
        continue
    a = v.to_numpy(dtype=float)
    man["columns"][c] = {
        "nan": float(np.mean(~np.isfinite(a))),
        "le_-90": float(np.mean(a <= -90)), "ge_90": float(np.mean(a >= 90)),
        "zero": float(np.mean(a == 0)),
        "q01_q50_q99": np.nanquantile(a, [0.01, 0.5, 0.99]).tolist(),
    }
json.dump(man, open(d / "manifest.json", "w"), indent=1)
print("galaxiesml manifest written", flush=True)
PY
}

pids=()
names=()
for name in camels gz_decals galaxiesml; do
  if [[ "$WHAT" == *",$name,"* ]]; then
    "stage_$name" & pids+=($!); names+=("$name")
  fi
done
rc=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then log "${names[$i]} rc=0"; else log "${names[$i]} FAILED"; rc=1; fi
done
log "DONE rc=$rc"
exit $rc
