#!/usr/bin/env bash
# Launch the torchregress 0.3.0 release benchmark on CANFAR (run on your machine).
#
#   scripts/canfar_launch_release.sh launch   # submit all job groups
#   scripts/canfar_launch_release.sh status   # canfar ps for this run
#   scripts/canfar_launch_release.sh stage    # one-off: stage slow datasets (Folktables ACS) on /arc
#   scripts/canfar_launch_release.sh stage_images  # one-off: stage the image_joint sets (CAMELS, GZ, GalaxiesML)
#   scripts/canfar_launch_release.sh report   # gates + summaries once groups finish
#   scripts/canfar_launch_release.sh pull     # artifacts off /arc -> .sessions/<RUN_TAG>.tgz
#   scripts/canfar_launch_release.sh logs     # events + log tail of each group -> release_logs.txt
#   scripts/canfar_launch_release.sh fill [group [ids]]  # (re)submit missing replicas as single sessions
#   DRY_RUN=1 scripts/canfar_launch_release.sh launch   # parse only, submit nothing
#   HARNESS_BRANCH=x LIB_BRANCH=y ... launch  # run pushed branch tips instead of origin/main
#   ALL_GPU=1 scripts/canfar_launch_release.sh launch   # every group on a GPU session
#   FLEX=1 scripts/canfar_launch_release.sh launch      # flexible CPU/RAM slices (queue-friendly)
#   RUN_GROUPS="fm image" scripts/canfar_launch_release.sh launch   # only some groups
#   JOINT_MAX_TEST=1000 ... launch   # joint_regression: score at most 1000 test rows per job
#   VARY_SPLIT=1 SEEDS=0,1,...,9 ... launch   # repeated random splits (one per seed)
#
# Needs: `canfar` CLI already logged in (`canfar auth login`) and both forks pushed
# (the script checks; sessions get the code from /arc, not from GitHub).  HF_TOKEN is optional (TabICL / sdm / TabPFN weights
# are public on the Hub).  TabPFN runs when a Prior Labs API key is found: env
# TABPFN_TOKEN, else the file ~/.canfar/tabpfn_token (the account must have
# accepted the TabPFN licence at https://ux.priorlabs.ai).
#
# Sizing (override with env): replicas x cores/RAM/GPU per group.
#   tabular  TAB_REPLICAS=12  8 cores 32 GB          (116 suite x dataset jobs x seeds)
#   sbi      SBI_REPLICAS=5   8 cores 32 GB          (5 sbibm tasks x seeds)
#   tabular_big BIG_REPLICAS=3 8 cores 128 GB, 1 GPU (tabular-suite jobs on >= 1M-row datasets)
#   fm       FM_REPLICAS=2    8 cores 64 GB, 1 GPU   (foundation models)
#   image    IMG_REPLICAS=6   8 cores 64 GB, 1 GPU   (image suites)
# Results: /arc/projects/astroai/torchregress/harness/runs/$RUN_TAG/<group>/
set -euo pipefail
# macOS ships bash 3.2: empty arrays are expanded as ${a[@]+"${a[@]}"} so set -u
# does not abort on them.

IMAGE="${IMAGE:-astroai/base:latest}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
LIB_DIR="${LIB_DIR:-$HERE/../torchregress}"
# RELEASE_STATE: a second run launched from this checkout keeps its own state file.
STATE="${RELEASE_STATE:-$HERE/.release_run}"
SEEDS="${SEEDS:-0,1,2}"  # comma-separated: env values must not contain spaces
EPOCHS="${EPOCHS:-60}"

die() { echo "ERROR: $*" >&2; exit 1; }

# Credentials, discovered the same way on the Mac and in an agent sandbox:
# - CANFAR: ~/.canfar/cadcproxy.pem (make ~/.ssl/cadcproxy.pem a symlink to it so
#   every `canfar login` refreshes this file), or a sandbox mount of ~/.canfar.
# - GitHub: none. The harness and torchregress commits are shipped as `git archive`
#   tarballs to /arc (scripts/_ship_src.sh); sessions unpack them, so no GitHub
#   credential is ever sent to CANFAR. Pushing first is still required (provenance).
export PATH="$HOME/.local/bin:$PATH"
if [ -z "${CANFAR_CERTIFICATE:-}" ]; then
  for c in "$HOME/.canfar/cadcproxy.pem" "$HOME/mnt/.canfar/cadcproxy.pem"; do
    if [ -s "$c" ]; then
      export CANFAR_CERTIFICATE="$c"
      export CANFAR_URL="${CANFAR_URL:-https://ws-uv.canfar.net/skaha/v1}"
      break
    fi
  done
fi
# Prior Labs key for TabPFN: kept next to the CANFAR cert (same folder the agent
# sandbox mounts), never in the repo.
# NO_TABPFN=1: launch without the TabPFN key (and without TabPFN rows).
if [ "${NO_TABPFN:-0}" = 1 ]; then
  unset TABPFN_TOKEN
elif [ -z "${TABPFN_TOKEN:-}" ]; then
  for f in "$HOME/.canfar/tabpfn_token" "$HOME/mnt/.canfar/tabpfn_token"; do
    if [ -s "$f" ]; then TABPFN_TOKEN="$(tr -d ' \n\r' < "$f")"; export TABPFN_TOKEN; break; fi
  done
fi
command -v canfar >/dev/null || die "canfar CLI not found (pip install canfar; canfar login)"
# shellcheck source=scripts/_ship_src.sh
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_ship_src.sh"
ship_release_src() { # ship HARNESS_REF and LIB_REF (when set) to /arc for the sessions
  ship_src "$HERE" torchregress-harness "$HARNESS_REF" >/dev/null || die "cannot ship harness $HARNESS_REF"
  if [ -n "${LIB_REF:-}" ]; then
    ship_src "$LIB_DIR" torchregress "$LIB_REF" >/dev/null || die "cannot ship torchregress $LIB_REF"
  fi
}

pushed_sha() { # <repo dir> [branch] -> HEAD sha, after checking it is on origin/<branch>
  local dir="$1" branch="${2:-main}" head remote
  head=$(git -C "$dir" rev-parse HEAD)
  remote=$(git -C "$dir" ls-remote origin "refs/heads/$branch" 2>/dev/null | cut -f1)
  [ "$head" = "$remote" ] || die "$dir: HEAD $head is not origin/$branch ($remote); push first"
  echo "$head"
}

# python3 -c payload without spaces: `canfar create headless` word-splits the
# command line, so the bootstrap travels hex-encoded and exec'd in the session.
bootstrap() { # <script path inside the harness repo>
  # Single-quoted literal, not a heredoc inside $(...): bash 3.2 misparses those.
  local code='import os, subprocess
w = "/scratch/bootstrap-" + os.environ["RUN_TAG"] + "-" + os.environ.get("GROUP", "report") + "-" + os.environ.get("REPLICA_ID", "1")
subprocess.run(["rm", "-rf", w], check=True)
os.makedirs(w)
tarball = os.environ["SRC_DIR"] + "/torchregress-harness-" + os.environ["HARNESS_REF"] + ".tar.gz"
subprocess.run(["tar", "-xzf", tarball, "-C", w], check=True)
os.execvp("bash", ["bash", w + "/torchregress-harness/SCRIPT"])'
  code="${code/SCRIPT/$1}"
  # No spaces (canfar word-splits the command) and no double quotes (Skaha
  # embeds the args in a double-quoted YAML list).
  printf "exec(bytes.fromhex('%s').decode())" "$(printf '%s' "$code" | od -An -tx1 | tr -d ' \n')"
}

# Skaha session names allow only letters, digits and '-'.
name_tag() { local t="${RUN_TAG#release_}"; echo "${t//_/}"; }

ENV_ARGS=()
set_env_args() {
  ENV_ARGS=(-e "RUN_TAG=$RUN_TAG" -e "HARNESS_REF=$HARNESS_REF" -e "LIB_REF=$LIB_REF"
    -e "SRC_DIR=$SRC_ARC_DIR" -e "SEEDS=$SEEDS" -e "EPOCHS=$EPOCHS"
    -e "JOB_TIMEOUT=${JOB_TIMEOUT:-6h}" -e "JOB_RETRIES=${JOB_RETRIES:-1}")
  [ -n "${HF_TOKEN:-}" ] && ENV_ARGS+=(-e "HF_TOKEN=$HF_TOKEN")
  [ "${WITH_TABPFN:-0}" = 1 ] && ENV_ARGS+=(-e "TORCHREGRESS_HARNESS_WITH_TABPFN=1")
  [ -n "${TABPFN_TOKEN:-}" ] && ENV_ARGS+=(-e "TABPFN_TOKEN=$TABPFN_TOKEN")
  [ "${ALL_GPU:-0}" = 1 ] && ENV_ARGS+=(-e "USE_GPU=1")
  # VARY_SPLIT=1: the train/test split of registry datasets follows the seed
  # (run_all.py --vary-split; repeated random splits for the evaluation protocol).
  [ "${VARY_SPLIT:-0}" = 1 ] && ENV_ARGS+=(-e "VARY_SPLIT=1")
  # RERUN_SUITES=image_conformal,image_robust: overwrite those suites' existing
  # artifacts (comma-separated: canfar word-splits env values).
  [ -n "${RERUN_SUITES:-}" ] && ENV_ARGS+=(-e "RERUN_SUITES=$RERUN_SUITES")
  case "${RERUN_SUITES:-}" in *[!A-Za-z0-9_,]*) die "RERUN_SUITES: letters, digits, _ and , only" ;; esac
  # JOB_FILTER (regex on "suite dataset") travels hex-encoded: canfar word-splits
  # env values and Skaha rejects some characters (a filter with spaces, '$' or
  # nested groups got HTTP 400 on 2026-10-14). skaha_release.sh decodes it.
  [ -n "${JOB_FILTER:-}" ] && ENV_ARGS+=(-e "JOB_FILTER_HEX=$(printf '%s' "$JOB_FILTER" | od -An -tx1 | tr -d ' \n')")
  [ -n "${DENSITY_METHODS:-}" ] && ENV_ARGS+=(-e "TORCHREGRESS_DENSITY_METHODS=$DENSITY_METHODS")
  [ -n "${NOISE_METHODS:-}" ] && ENV_ARGS+=(-e "TORCHREGRESS_NOISE_METHODS=$NOISE_METHODS")
  [ -n "${NFM_ARCH:-}" ] && ENV_ARGS+=(-e "TORCHREGRESS_NFM_ARCH=$NFM_ARCH")
  # joint_regression: cap the scored test rows (JOINT_MAX_TEST=1000) and/or restrict
  # the rows of a run (JOINT_METHODS=fast, flow or a comma-separated list of methods).
  [ -n "${JOINT_MAX_TEST:-}" ] && ENV_ARGS+=(-e "TORCHREGRESS_JOINT_MAX_TEST=$JOINT_MAX_TEST")
  [ -n "${JOINT_METHODS:-}" ] && ENV_ARGS+=(-e "TORCHREGRESS_JOINT_METHODS=$JOINT_METHODS")
  case "${JOINT_MAX_TEST:-}" in *[!0-9]*) die "JOINT_MAX_TEST: digits only" ;; esac
  case "${JOINT_METHODS:-}" in *[!A-Za-z0-9_,]*) die "JOINT_METHODS: letters, digits, _ and , only" ;; esac
  [ -n "${NFM_LAYERS:-}" ] && ENV_ARGS+=(-e "TORCHREGRESS_NFM_LAYERS=$NFM_LAYERS")
  [ -n "${NFM_HIDDEN:-}" ] && ENV_ARGS+=(-e "TORCHREGRESS_NFM_HIDDEN=$NFM_HIDDEN")
  [ -n "${NFM_NLL_WEIGHT:-}" ] && ENV_ARGS+=(-e "TORCHREGRESS_NFM_NLL_WEIGHT=$NFM_NLL_WEIGHT")
  [ -n "${NFM_TARFLOW_LAYERS:-}" ] && ENV_ARGS+=(-e "TORCHREGRESS_NFM_TARFLOW_LAYERS=$NFM_TARFLOW_LAYERS")
  [ -n "${HARNESS_CACHE:-}" ] && ENV_ARGS+=(-e "TORCHREGRESS_HARNESS_CACHE=$HARNESS_CACHE")
  return 0
}
DRY=()
[ "${DRY_RUN:-0}" = 1 ] && DRY=(--dry-run)

group_spec() { # <group> -> "replicas cpu memGB gpu"
  # ALL_GPU=1 gives every group one GPU (and the CUDA pixi env in the session).
  # CPU_OVERRIDE shrinks the CPU request when the full group slice does not
  # schedule on a busy cluster (MEM_GB does the same for memory).
  local __spec
  if [ "${ALL_GPU:-0}" = 1 ]; then
    case "$1" in
      tabular) __spec="${TAB_REPLICAS:-12} 8 32 1" ;;
      sbi) __spec="${SBI_REPLICAS:-5} 8 32 1" ;;
      fm) __spec="${FM_REPLICAS:-2} 8 64 1" ;;
      image) __spec="${IMG_REPLICAS:-6} 8 64 1" ;;
      *) __spec="" ;;
    esac
    if [ -n "$__spec" ]; then
      set -- $__spec
      echo "$1 ${CPU_OVERRIDE:-$2} ${MEM_GB:-$3} 1"
      return
    fi
  fi
  if [ "${ALL_GPU:-0}" = 1 ]; then
    case "$1" in
      tabular) echo "${TAB_REPLICAS:-12} 8 32 1" ; return ;;
      sbi) echo "${SBI_REPLICAS:-5} 8 32 1" ; return ;;
    esac
  fi
  case "$1" in
    tabular) echo "${TAB_REPLICAS:-12} 8 32 0" ;;
    sbi) echo "${SBI_REPLICAS:-5} 8 32 0" ;;
    fm) echo "${FM_REPLICAS:-2} 8 64 1" ;;
    tabular_big) echo "${BIG_REPLICAS:-3} 8 128 1" ;;  # >= 1M-row datasets (tools/release_jobs.py)
    image) echo "${IMG_REPLICAS:-6} 8 64 1" ;;
    *) die "unknown group: $1" ;;
  esac
}

record_sessions() { # <group> <canfar output>: remember session ids for `logs`
  echo "$2" | sed -n 's/^ *- \([a-z0-9]\{6,\}\)$/\1/p' | sed "s/^/SESSION_$1=/" >> "$STATE"
}

failed_replicas() { # <group> <canfar output> -> replica numbers Skaha refused to create
  echo "$2" | sed -n "s/.*Failed to create session.*'trr-${1//_/-}-[0-9]*-\([0-9][0-9]*\)'.*/\1/p" | sort -n | uniq
}

create() { # <name> <cpu> <mem> <gpu> <replicas> [-e K=V ...]: one canfar create, output on stdout
  local name="$1" cpu="$2" mem="$3" gpu="$4" reps="$5" gpu_args=() size_args=()
  shift 5
  [ "$gpu" -gt 0 ] && gpu_args=(--gpu "$gpu")
  # FLEX=1 asks for flexible CPU/RAM so sessions can schedule on heterogeneous
  # spare capacity; otherwise reserve the (often scarce) exact slice.
  if [ "${FLEX:-0}" = 1 ]; then
    size_args=()  # omitted CPU/RAM = flexible allocation by the server
  else
    size_args=(--cpu "$cpu" --memory "$mem")
  fi
  canfar create headless "$IMAGE" ${DRY[@]+"${DRY[@]}"} --name "$name" \
    ${size_args[@]+"${size_args[@]}"} ${gpu_args[@]+"${gpu_args[@]}"} --replicas "$reps" \
    ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} "$@" \
    -- python3 -c "$(bootstrap scripts/skaha_release.sh)" 2>&1
}

fill_group() { # <group> <replica ids...>: one single-replica session per missing shard
  local group="$1" reps cpu mem gpu id out still=""
  shift
  read -r reps cpu mem gpu <<< "$(group_spec "$group")"
  mem="${MEM_GB:-$mem}"  # MEM_GB=128 for the 1.5M-row folktables shards
  for id in "$@"; do
    echo ">> $group: shard $id of $reps (single session)"
    out=$(create "trr-${group//_/-}-$(name_tag)-s$id" "$cpu" "$mem" "$gpu" 1 \
      -e "GROUP=$group" -e "SHARD_ID=$id" -e "SHARD_COUNT=$reps") || true
    echo "$out" | redact
    if echo "$out" | grep -q "Successfully created"; then
      record_sessions "$group" "$out"
    else
      still="${still:+$still,}$id"
    fi
  done
  # Forget the old failure list for this group, keep what is still missing.
  sed -i.bak "/^FAILED_$group=/d" "$STATE" && rm -f "$STATE.bak"
  if [ -n "$still" ]; then
    echo "FAILED_$group=$still" >> "$STATE"
    echo "!! $group shards still not created: $still (retry: $0 fill $group)"
  fi
}

launch_group() { # <group>
  local group="$1" reps cpu mem gpu out failed
  read -r reps cpu mem gpu <<< "$(group_spec "$group")"
  mem="${MEM_GB:-$mem}"  # MEM_GB=128 for the 1.5M-row folktables shards
  echo ">> $group: $reps replicas, ${cpu}c/${mem}G, gpu=$gpu"
  out=$(create "trr-${group//_/-}-$(name_tag)" "$cpu" "$mem" "$gpu" "$reps" -e "GROUP=$group") \
    || { echo "$out" | redact; die "$group: canfar create failed"; }
  echo "$out" | redact
  record_sessions "$group" "$out"
  # Skaha sometimes refuses a few replicas of a batch: resubmit those shards once.
  failed=$(failed_replicas "$group" "$out")
  if [ -n "$failed" ]; then
    echo "!! $group: replicas reported as not created: $(echo $failed); re-checking in 30 s"
    sleep "${FILL_DELAY:-30}"
    # Skaha's "failed" report is not reliable (2026-10-13: 9 of 24 reported
    # replicas were running): resubmit only those absent from `canfar ps`.
    local running id still=""
    running=$(canfar ps --all 2>/dev/null | awk '{print $2}')
    for id in $failed; do
      echo "$running" | grep -qx "trr-${group//_/-}-$(name_tag)-$id" || still="$still $id"
    done
    failed="${still# }"
    [ -n "$failed" ] || { echo "   all reported replicas exist; nothing to resubmit"; return 0; }
    echo "!! $group: resubmitting missing replicas: $failed"
    # shellcheck disable=SC2086
    fill_group "$group" $failed
  fi
}

load_state() {
  [ -f "$STATE" ] || die "no run launched from here ($STATE missing)"
  # shellcheck disable=SC1090
  . "$STATE"
}

# canfar prints full request URLs (with the env) on errors: never echo a token.
redact() {
  # Exact-value redaction of every secret we pass, then pattern fallbacks.  The
  # canfar CLI must not wrap lines (COLUMNS below): a token split across two
  # lines escapes both kinds of redaction (seen 2026-10-13).
  GHT="${GH_TOKEN:-}" PFT="${TABPFN_TOKEN:-}" HFT="${HF_TOKEN:-}" perl -pe '
    BEGIN { @t = grep { length } @ENV{qw(GHT PFT HFT)} }
    for my $t (@t) { s/\Q$t\E/REDACTED/g }
    s/(gh[opsu]_)[A-Za-z0-9]{8,}/$1REDACTED/g; s/(hf_)[A-Za-z0-9]{8,}/$1REDACTED/g;
    s/(TABPFN_TOKEN(%3D|=))[^&\s]+/$1REDACTED/g; s/(GH_TOKEN(%3D|=))[^&\s]+/$1REDACTED/g'
}
# Never let rich wrap canfar's error output (see redact).
export COLUMNS=100000

case "${1:-}" in
  launch)
    HARNESS_REF=$(pushed_sha "$HERE" "${HARNESS_BRANCH:-main}")
    LIB_REF=$(pushed_sha "$LIB_DIR" "${LIB_BRANCH:-main}")
    ship_release_src
    RUN_TAG="release_$(date +%Y%m%d_%H%M)"
    printf 'RUN_TAG=%s\nHARNESS_REF=%s\nLIB_REF=%s\n' "$RUN_TAG" "$HARNESS_REF" "$LIB_REF" > "$STATE"
    set_env_args
    echo "run $RUN_TAG  harness $HARNESS_REF  torchregress $LIB_REF  image $IMAGE"
    # RUN_GROUPS="fm image" launches a subset (default: all four).
    for group in ${RUN_GROUPS:-tabular tabular_big sbi fm image}; do launch_group "$group"; done
    echo "state saved to $STATE; check progress with: $0 status"
    ;;
  status)
    load_state
    canfar ps --all | grep -E "NAME|trr-.*-$(name_tag)" || true
    grep '^FAILED_' "$STATE" | sed 's/^FAILED_/never created: /' || true
    echo "logs: /arc/projects/astroai/torchregress/harness/runs/$RUN_TAG/<group>/logs/"
    ;;
  logs)
    # Logs + events of the first session of each group (or of every session with ALL=1)
    # into release_logs.txt, tokens redacted: paste or share that file.
    load_state
    out="$HERE/release_logs.txt"; : > "$out"
    for group in tabular tabular_big sbi fm image report; do
      ids=$(sed -n "s/^SESSION_$group=//p" "$STATE")
      [ -n "$ids" ] || continue
      [ "${ALL:-0}" = 1 ] || ids=$(echo "$ids" | head -n 1)
      for id in $ids; do
        { echo "===== $group $id ====="; canfar events "$id" 2>&1; canfar logs "$id" 2>&1 | tail -n "${TAIL:-80}"; } | redact >> "$out"
      done
    done
    echo "wrote $out"
    ;;
  fill)
    # fill                 every group's FAILED_<group> shards from the state file
    # fill tabular 3,6     those replica numbers (1-based, as in the session names)
    # FILL_LIB_LATEST=1    use the current pushed torchregress, not the run's LIB_REF
    load_state
    # Fill sessions run the harness HEAD (it must know SHARD_ID); the benchmark
    # code itself is unchanged when only scripts/ moved since the launch.
    HARNESS_REF=$(pushed_sha "$HERE" "${HARNESS_BRANCH:-main}")
    echo "FILL_HARNESS_REF=$HARNESS_REF" >> "$STATE"
    # FILL_LIB_LATEST=1: run the fill against the current pushed torchregress
    # (a library fix needed by the refilled jobs) instead of the run's pin.
    if [ "${FILL_LIB_LATEST:-0}" = 1 ]; then
      LIB_REF=$(pushed_sha "$LIB_DIR" "${LIB_BRANCH:-main}")
      echo "FILL_LIB_REF=$LIB_REF" >> "$STATE"
    fi
    ship_release_src
    set_env_args
    echo "run $RUN_TAG  fill harness $HARNESS_REF  torchregress $LIB_REF"
    if [ -n "${2:-}" ]; then
      ids="${3:-$(sed -n "s/^FAILED_$2=//p" "$STATE")}"
      [ -n "$ids" ] || die "no missing shards recorded for $2; pass ids, e.g. $0 fill $2 3,6"
      # shellcheck disable=SC2086
      fill_group "$2" ${ids//,/ }
    else
      found=0
      for group in tabular tabular_big sbi fm image; do
        ids=$(sed -n "s/^FAILED_$group=//p" "$STATE")
        [ -n "$ids" ] || continue
        found=1
        # shellcheck disable=SC2086
        fill_group "$group" ${ids//,/ }
      done
      [ "$found" = 1 ] || echo "nothing to fill (no FAILED_<group> lines in $STATE)"
    fi
    ;;
  report)
    load_state
    ship_release_src
    set_env_args
    out=$(canfar create headless "$IMAGE" ${DRY[@]+"${DRY[@]}"} --name "trr-report-$(name_tag)" \
      --cpu 4 --memory 16 ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} -- python3 -c "$(bootstrap scripts/skaha_release_report.sh)" 2>&1) \
      || { echo "$out" | redact; die "report: canfar create failed"; }
    echo "$out" | redact
    record_sessions report "$out"
    echo "report -> /arc/projects/astroai/torchregress/harness/runs/$RUN_TAG/report/"
    ;;
  pull)
    # Copy the run's JSON artifacts (and report/) off /arc into
    # .sessions/<RUN_TAG>.tgz: one small headless session prints the tarball
    # base64-encoded, and `canfar logs` reads it back. PULL_GROUPS limits the
    # groups (default: tabular tabular_big sbi fm image report).
    load_state
    groups="${PULL_GROUPS:-tabular tabular_big sbi fm image report}"
    code='import base64, glob, io, os, tarfile, time
r = "/arc/projects/astroai/torchregress/harness/runs/" + os.environ["RUN_TAG"]
fs = []
for g in os.environ["PULL_GROUPS"].split(","):
    fs += sorted(glob.glob(r + "/" + g + "/*.json") + glob.glob(r + "/" + g + "/*.md") + glob.glob(r + "/" + g + "/*.txt"))
print("NFILES", len(fs), flush=True)
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as t:
    for f in fs:
        t.add(f, arcname=os.path.relpath(f, r))
b = base64.b64encode(buf.getvalue()).decode()
print("@@BEGIN", flush=True)
for i in range(0, len(b), 4000):
    print(b[i : i + 4000], flush=True)
print("@@END", flush=True)
time.sleep(900)'
    hex=$(printf '%s' "$code" | od -An -tx1 | tr -d ' \n')
    out=$(canfar create headless "$IMAGE" ${DRY[@]+"${DRY[@]}"} --name "trr-pull-$(name_tag)" --cpu 1 --memory 4 \
      -e "RUN_TAG=$RUN_TAG" -e "PULL_GROUPS=${groups// /,}" -- python3 -c "exec(bytes.fromhex('$hex').decode())" 2>&1) \
      || { echo "$out" | redact; die "pull: canfar create failed"; }
    id=$(echo "$out" | sed -n "s/.*(ID: \([a-z0-9]*\)).*/\1/p" | head -1)
    [ -n "$id" ] || die "pull: no session id in: $out"
    dest="$HERE/.sessions/$RUN_TAG.tgz"; mkdir -p "$HERE/.sessions"
    log_file=$(mktemp)
    for _ in $(seq 1 40); do  # up to ~10 min for the image pull and the tarball
      sleep 15
      canfar logs "$id" > "$log_file" 2>&1 || true
      grep -q '^@@END' "$log_file" && break
    done
    canfar delete -f "$id" >/dev/null 2>&1 || true
    grep -q '^@@END' "$log_file" || die "pull: no complete tarball in the logs of $id"
    python3 - "$log_file" "$dest" <<'PY'
import base64, re, sys
text = open(sys.argv[1]).read()
body = text.split("@@BEGIN", 1)[1].split("@@END", 1)[0]
open(sys.argv[2], "wb").write(base64.b64decode("".join(re.findall(r"[A-Za-z0-9+/=]+", body))))
PY
    echo "pulled $(tar tzf "$dest" | wc -l | tr -d ' ') files -> $dest"
    rm -f "$log_file"
    ;;
  stage)
    # One-off: stage slow real datasets on /arc (scripts/skaha_stage_data.sh).
    HARNESS_REF=$(pushed_sha "$HERE" "${HARNESS_BRANCH:-main}")
    LIB_REF=$(pushed_sha "$LIB_DIR" "${LIB_BRANCH:-main}")
    RUN_TAG="stage_$(date +%Y%m%d_%H%M)"
    ship_release_src
    set_env_args
    # STAGE_WHAT=tabred (or folktables): stage only those (default: both).
    [ -n "${STAGE_WHAT:-}" ] && ENV_ARGS+=(-e "STAGE_WHAT=$STAGE_WHAT")
    out=$(canfar create headless "$IMAGE" ${DRY[@]+"${DRY[@]}"} --name "trr-stage-$(name_tag)" \
      --cpu 4 --memory 16 ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} -- python3 -c "$(bootstrap scripts/skaha_stage_data.sh)" 2>&1) \
      || { echo "$out" | redact; die "stage: canfar create failed"; }
    echo "$out" | redact
    echo "stage -> /arc/projects/astroai/torchregress/harness/datasets/staged/stage.log"
    ;;
  stage_images)
    # One-off: the real-image sets of suites/image/image_joint.py (scripts/skaha_stage_image_joint.sh).
    HARNESS_REF=$(pushed_sha "$HERE" "${HARNESS_BRANCH:-main}")
    LIB_REF=$(pushed_sha "$LIB_DIR" "${LIB_BRANCH:-main}")
    RUN_TAG="stageimg_$(date +%Y%m%d_%H%M)"
    ship_release_src
    set_env_args
    # STAGE_WHAT=camels,gz_decals,galaxiesml (default: all three).
    [ -n "${STAGE_WHAT:-}" ] && ENV_ARGS+=(-e "STAGE_WHAT=$STAGE_WHAT")
    out=$(canfar create headless "$IMAGE" ${DRY[@]+"${DRY[@]}"} --name "trr-stageimg-$(name_tag)" \
      --cpu 4 --memory 16 ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} -- python3 -c "$(bootstrap scripts/skaha_stage_image_joint.sh)" 2>&1) \
      || { echo "$out" | redact; die "stage_images: canfar create failed"; }
    echo "$out" | redact
    echo "stage_images -> /arc/projects/astroai/torchregress/harness/datasets/staged/stage_image_joint.log"
    ;;
  *)
    sed -n '2,25p' "$0"; exit 1 ;;
esac
