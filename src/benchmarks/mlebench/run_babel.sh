#!/usr/bin/env bash
# Run MLE-bench Harbor tasks built with --mount-data on a Babel compute node (Singularity, no Docker/SAIL).
#
#   src/benchmarks/mlebench/run_babel.sh TASK_DIR [TASK_DIR ...]
#
# Babel's singularity.conf mounts host filesystems (hostfs: /home autofs with every user's NFS home, ...) wherever the
# image has the directory, and under --fakeroot the agent reads them as us; so hostfs and bind-paths are turned off.
#
# One `harbor run` per task: its public data (task.toml [metadata] public_data) is bind-mounted read-only at
# /workspace/public; test answers stay in tests/ (uploaded only for the final grade). Images and sandboxes are built
# on node-local scratch (harbor-singularity-hpc bakes the Dockerfile layers once per node).
#
# Env: AGENT (default oracle; e.g. src.rollout.openhands_agent:CondensingOpenHandsSDK), JOBS_DIR (default
#      <task parent>/../jobs), JOB_PREFIX (default mlebench), N_ATTEMPTS (default 1),
#      GRADER_PY (host grader's python; default the prepare env's), RESUME=1 (fixed job names; resume an existing job, see below),
#      RESUME_LLM_BASE_URL, RESUME_LLM_API_KEY (on resume: the agent's new LLM_BASE_URL, and its API key, which Harbor
#      saves masked),
#      AGENT_ARGS (extra harbor args, e.g. --ae LLM_BASE_URL=... -m ...), SCRATCH (default /scratch/$USER/hsh),
#      STAGE_DATA (1: copy the public data to node-local scratch first, see stage_public; 0: mount it from the shared disk),
#      DATA_ENV_FILE (tasks from a data server: its URL and token, see datasource.py; default ~/.config/msl/mledata.env).
set -uo pipefail
cd "$(dirname "$0")/../../.."
HARBOR=.venv/bin/harbor
AGENT=${AGENT:-oracle}
SCRATCH=${SCRATCH:-/scratch/$USER/hsh}
mkdir -p "$SCRATCH/sandbox" "$SCRATCH/images" "$SCRATCH/tmp" "$SCRATCH/validate"
# The host grader runs in the prepare environment (MLE-bench pinned + pandas<3, as in the image).
GRADER_PY=${GRADER_PY:-src/benchmarks/mlebench/prepare/.venv/bin/python}
[ -x "$GRADER_PY" ] || uv sync -q --project src/benchmarks/mlebench/prepare
export SINGULARITY_TMPDIR="$SCRATCH/tmp" APPTAINER_TMPDIR="$SCRATCH/tmp"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
# Node-local copy of a task's public data (STAGE_DATA=1, the default): the shared disk is slow for training reads.
# /scratch/$USER/mlestage/<key>/public, key = hash of the source path and its mtime, so the path is the same on every
# node (a job resumed elsewhere finds its saved mount) and changes when the data is rebuilt. Per entry, a lock file:
# the copy is made under an exclusive lock (other trials on the node wait on a shared lock, then reuse it: no
# duplicate copies), and every trial using the copy holds a shared lock until its harbor run ends, so eviction (oldest-used first, when
# scratch lacks room) never removes data in use. If there is no room even then, the shared-disk path is used.
# Tasks from a data server (task.toml public_data_url / val_answers_url; src/benchmarks/mlebench/datasource.py, env
# DATA_ENV_FILE): each archive is downloaded into a stage entry the same way (key = hash of its path and sha256),
# whatever STAGE_DATA says, as there is no shared-disk copy to fall back on. The validation answers are staged like
# this too: the stage is user-only and never mounted (only an entry's public/ is, for the public data).
STAGE_ROOT=${STAGE_ROOT:-/scratch/$USER/mlestage}
mkdir -p "$STAGE_ROOT" && chmod 700 "$STAGE_ROOT"
# stage_entry KEY SIZE_KB FILL...: `FILL... <dir>` makes the entry's data once per node, under the entry's lock.
# Sets STAGED (the data's path) and SFD (the open lock, closed after the run); returns 1 (no lock held) if there is
# no room or FILL fails.
stage_entry() {
    local key=$1 need=$2 ent avail old ofd
    shift 2
    STAGED=; SFD=
    ent=$STAGE_ROOT/$key
    mkdir -p "$ent" || return 1
    exec {SFD}>"$ent/lock"
    flock -s "$SFD"   # waits while another trial copies; then, if the copy is done, use it
    [ -f "$ent/complete" ] || flock -x "$SFD"   # (re)check under the exclusive lock: copy once
    if [ ! -f "$ent/complete" ]; then
        rm -rf "${ent:?}/public" "${ent:?}/tmp"
        need=$(( need + 20 * 1024 * 1024 ))   # + 20 GB headroom for sandboxes, KB
        avail=$(df -k --output=avail "$STAGE_ROOT" | tail -1)
        for old in $(ls -1tr "$STAGE_ROOT"/*/last_used 2>/dev/null); do   # oldest-used first
            [ "$avail" -ge "$need" ] && break
            old=$(dirname "$old"); [ "$old" = "$ent" ] && continue
            exec {ofd}>"$old/lock"
            if flock -xn "$ofd"; then rm -rf "${old:?}"; avail=$(df -k --output=avail "$STAGE_ROOT" | tail -1); fi
            exec {ofd}>&-
        done
        if [ "$avail" -lt "$need" ]; then
            echo "    stage: not enough room on $STAGE_ROOT ($(( need / 1024 / 1024 )) GB needed)"
            exec {SFD}>&-; SFD=; return 1
        fi
        echo "    stage: $1 ... -> $ent/public ($(( need / 1024 / 1024 - 20 )) GB)"
        "$@" "$ent/tmp" && mv "$ent/tmp" "$ent/public" && echo "$*" > "$ent/complete" || {
            echo "    stage: failed"; rm -rf "${ent:?}/tmp" "${ent:?}/public"
            exec {SFD}>&-; SFD=; return 1; }
    fi
    touch "$ent/last_used"
    flock -s "$SFD"   # downgrade: other trials may use (not evict) it now
    STAGED=$ent/public
}
# A path on the shared disk: a node-local copy, or (STAGE_DATA=0, no room, copy failed) the path itself.
stage_public() {
    local src=$1
    STAGED=$src; SFD=
    [ "${STAGE_DATA:-1}" = 1 ] || return 0
    stage_entry "$(printf '%s %s' "$src" "$(stat -c %Y "$src")" | sha1sum | cut -c1-16)" "$(du -sk "$src" | cut -f1)" \
        cp -a "$src" || { echo "    stage: using the shared disk"; STAGED=$src; SFD=; }
}
# stage_url REL [SHA256 UNPACKED_BYTES]: an archive on the data server (path relative to its root), downloaded and
# checked once per node. SHA256 and size come from task.toml (pack writes them), so a node that already holds the
# archive needs no server; only tasks packed before that ask the server for them.
DS=(.venv/bin/python -m src.benchmarks.mlebench.datasource)
stage_url() {
    local rel=$1 sha=${2:-} bytes=${3:-} info
    if [ -z "$sha" ] || [ -z "$bytes" ]; then
        info=$("${DS[@]}" info "$rel") || return 1
        read -r sha bytes <<< "$info"
    fi
    stage_entry "$(printf 'url %s %s' "$rel" "$sha" | sha1sum | cut -c1-16)" $(( bytes / 1024 + 1 )) \
        "${DS[@]}" fetch "$rel" --sha256 "$sha" --dest
}
rc=0
for TASK in "$@"; do
    TASK=$(realpath "$TASK")
    NAME=$(basename "$TASK")
    # Data locations: local paths (public_data, val_answers) or archives on a data server (*_url).
    IFS='|' read -r PUB PUB_URL PUB_SHA PUB_BYTES VAL VAL_URL VAL_SHA VAL_BYTES < <(.venv/bin/python -c 'import sys,tomllib
m = tomllib.load(open(sys.argv[1], "rb")).get("metadata", {})
print(*(m.get(f"{d}{s}", "") for d in ("public_data", "val_answers") for s in ("", "_url", "_sha256", "_unpacked_bytes")),
      sep="|")' "$TASK/task.toml")
    PFD=; VFD=
    if [ -n "$PUB_URL" ]; then
        stage_url "$PUB_URL" "$PUB_SHA" "$PUB_BYTES" || { echo "SKIP $NAME: could not download its public data ($PUB_URL)"; rc=1; continue; }
        PUB=$STAGED; PFD=$SFD
        if [ -n "$VAL_URL" ]; then
            stage_url "$VAL_URL" "$VAL_SHA" "$VAL_BYTES" || { echo "SKIP $NAME: could not download its validation answers"; exec {PFD}>&-; rc=1; continue; }
            VAL=$STAGED; VFD=$SFD
        fi
    else
        [ -n "$PUB" ] || { echo "SKIP $NAME: no metadata.public_data (build with --mount-data)"; rc=1; continue; }
        [ -d "$PUB" ] || { echo "SKIP $NAME: public data $PUB missing"; rc=1; continue; }
        stage_public "$PUB"; PUB=$STAGED; PFD=$SFD
    fi
    JOBS_DIR=${JOBS_DIR:-$(dirname "$(dirname "$TASK")")/jobs}
    # RESUME=1: a fixed job name, so a rerun (after preemption or resubmission) resumes the same Harbor job.
    if [ "${RESUME:-0}" = 1 ]; then JOB="${JOB_PREFIX:-mlebench}-$NAME"; else JOB="${JOB_PREFIX:-mlebench}-$NAME-$(date +%Y%m%d-%H%M%S)"; fi
    MOUNTS=$(printf '{"type":"bind","source":"%s","target":"/workspace/public:ro"}' "$PUB")
    # Validation split: the answers and the signing key stay on the host; validate_host.py grades `validate` calls
    # there, and only its endpoint (url + token) is mounted into the container.
    VPID=
    if [ -n "$VAL" ]; then
        # A fixed path per job (the saved job config mounts it); a new token on every start.
        EP="$JOBS_DIR/.endpoints/$JOB"
        mkdir -p "$EP" && chmod 700 "$JOBS_DIR/.endpoints" "$EP" && rm -f "$EP/endpoint"
        "$GRADER_PY" src/benchmarks/mlebench/validate_host.py --competition "$NAME" --answers "$VAL" \
            --key "$TASK/environment/score_key" --endpoint-dir "$EP" --log "$JOBS_DIR/$JOB.validate.jsonl" \
            > "$EP/server.log" 2>&1 &
        VPID=$!
        for _ in $(seq 120); do [ -f "$EP/endpoint" ] || ! kill -0 $VPID 2>/dev/null && break; sleep 1; done
        [ -f "$EP/endpoint" ] || { echo "SKIP $NAME: host grader failed: $(tail -3 "$EP/server.log")"; kill $VPID 2>/dev/null; for fd in $PFD $VFD; do exec {fd}>&-; done; rc=1; continue; }
        MOUNTS+=$(printf ',{"type":"bind","source":"%s","target":"/etc/msl-validate:ro"}' "$EP")
    fi
    MOUNTS="[$MOUNTS]"
    echo "=== $(date +%T) $NAME  public=$PUB  agent=$AGENT${VAL:+  host-validate=$EP}"
    if [ "${RESUME:-0}" = 1 ] && [ -f "$JOBS_DIR/$JOB/config.json" ]; then
        # Resume: Harbor keeps every finished trial and reruns the rest (no result.json, or a result whose error is
        # one of the -f types: cut short by preemption, or the agent's download failed before it started). Only what
        # changes between starts is updated in the saved configs (the job's and every trial's): the model server's URL
        # (a new port per Slurm job).
        .venv/bin/python - "$JOBS_DIR/$JOB/config.json" "${RESUME_LLM_BASE_URL:-}" "${RESUME_LLM_API_KEY:-}" <<'PY'
import glob, json, os, sys
path, url, key = sys.argv[1], sys.argv[2], sys.argv[3]


def set_url(agent):
    # Harbor saves the API key masked ("****", "[REDACTED]", not consistently), so saved configs never match as
    # read: write the real (non-secret) key back everywhere, with the new URL.
    env = agent.get("env") if isinstance(agent, dict) else None
    if not isinstance(env, dict):
        return
    if url and "LLM_BASE_URL" in env:
        env["LLM_BASE_URL"] = url
    if key and "LLM_API_KEY" in env:
        env["LLM_API_KEY"] = key


def rewrite(p, edit):
    cfg = json.load(open(p))
    edit(cfg)
    tmp = p + ".tmp"
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump(cfg, f, indent=4)
    os.replace(tmp, p)


rewrite(path, lambda c: [set_url(a) for a in c.get("agents", [])])
# Harbor matches the finished trials' saved configs against the job's: they must carry the same URL too.
job = os.path.dirname(path)
for p in glob.glob(f"{job}/*/config.json"):
    rewrite(p, lambda c: set_url(c.get("agent")))
for p in glob.glob(f"{job}/*/result.json"):
    try:
        rewrite(p, lambda c: set_url((c.get("config") or {}).get("agent")))
    except (OSError, ValueError):
        pass  # unreadable result: Harbor reruns that trial anyway
PY
        # Harbor's lock.json also records every trial's agent settings (old URL, masked key) and refuses a job whose
        # resolved lock differs; it is only that consistency check, so drop it and let Harbor write a fresh one.
        rm -f "$JOBS_DIR/$JOB/lock.json"
        echo "    resuming $JOBS_DIR/$JOB ($(find "$JOBS_DIR/$JOB" -mindepth 2 -maxdepth 2 -name result.json | wc -l) trial results so far)"
        "$HARBOR" job resume -p "$JOBS_DIR/$JOB" -f CancelledError -f NetworkConnectionError || rc=1
        [ -n "$VPID" ] && { kill $VPID 2>/dev/null; wait $VPID 2>/dev/null; }
        for fd in $PFD $VFD; do exec {fd}>&-; done
        continue
    fi
    # shellcheck disable=SC2086  # AGENT_ARGS is a list of flags
    "$HARBOR" run -p "$TASK" -a "$AGENT" -k "${N_ATTEMPTS:-1}" -n "${N_ATTEMPTS:-1}" \
        -e harbor_singularity_hpc.environment:SingularityWritableEnvironment \
        --ek singularity_no_mount=home,tmp,bind-paths,hostfs \
        --ek "singularity_sandbox_dir=$SCRATCH/sandbox" --ek "singularity_image_cache_dir=$SCRATCH/images" \
        --mounts "$MOUNTS" ${AGENT_ARGS:-} \
        -o "$JOBS_DIR" --job-name "$JOB" -y --quiet || rc=1
    [ -n "$VPID" ] && { kill $VPID 2>/dev/null; wait $VPID 2>/dev/null; }
    for fd in $PFD $VFD; do exec {fd}>&-; done
done
exit $rc
