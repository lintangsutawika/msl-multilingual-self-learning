#!/usr/bin/env bash
# End-to-end test of the MLE-bench data server (DATA_SERVER.md) on Babel: every part, one PASS/FAIL line per check.
#
#   src/benchmarks/mlebench/test_data_server.sh WORK SPLIT_TASK_DIR [SPLIT_TASK_DIR ...]
#
# Run from the repo root on a login or interactive node (it serves the data from there, and waits for its Slurm jobs:
# 20-60 min). SPLIT_TASK_DIR: split tasks built with --mount-data whose data is on the shared disk (two or three small
# lite ones, e.g. random-acts-of-pizza, spooky-author-identification). WORK: a new directory on the shared disk; the
# test writes only there and in its own /scratch stages, which it removes. The secrets it makes (a test token) stay in
# WORK/secrets (mode 700) and are never printed.
#
# Env: SBATCH_ARGS (account/partition/qos of the CPU jobs; default Babel's teruko preempt CPU queue),
#      SWEEP=1: also run one short agent sweep through agent_babel_remote.sbatch with the downloaded tasks (uses the
#      remote model: LLM_ENV_FILE, LLM_PREFIX as in that script); PORT (server port; default a free one).
#
# Part 1, here: pack (permissions, checksums pinned in task.toml, repacking); serve (token, Range, 416, paths outside
# ROOT); the client (errors, checksums, retries, parallel downloads, fetch-tasks keeping the old task on failure);
# the model proxy of agent_babel.sbatch (key added, token cap, a port held by another process).
# Part 2, a Slurm job on another node: run_babel.sh with the oracle, the same tasks read from the shared disk
# (reference) and downloaded from this node; then reuse, concurrent runs, an old-format task, no server, a pinned
# checksum the server no longer has. Scores must equal the reference; the server's log shows what was downloaded.
# Part 3 (SWEEP=1): agent_babel_remote.sbatch on one downloaded task, DATA_ENV_FILE set.
set -uo pipefail
[ $# -ge 2 ] || { sed -n '2,/^set /p' "$0" | sed '$d'; exit 2; }
# The repo root; a Slurm job runs a copy of this script, so there it is the submit dir (the driver submits from it).
if [ "$1" = --client ]; then cd "${SLURM_SUBMIT_DIR:?}"; else cd "$(dirname "$0")/../../.."; fi
umask 022
PY=.venv/bin/python
DS=("$PY" -m src.benchmarks.mlebench.datasource)
SBATCH_ARGS=${SBATCH_ARGS:---account=teruko --partition=preempt --qos=preempt_cpu_qos}

pass() { echo "PASS  $1" | tee -a "$RES"; }
fail() { echo "FAIL  $1${2:+  ($2)}" | tee -a "$RES"; }
t() { local n=$1; shift; if eval "$*"; then pass "$n"; else fail "$n" "${DETAIL:-}"; fi; DETAIL=; }
# run CMD...: OUT (stdout+stderr), RC, SECS
run() { local s=$SECONDS; OUT=$("$@" 2>&1); RC=$?; SECS=$((SECONDS - s)); }
clean_err() { ! grep -q Traceback <<< "$OUT"; }
free_port() { "$PY" -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1])'; }
# scores JOBS_DIR PREFIX: "<competition> <test score> <validation score>" per run, sorted
scores() {
    "$PY" - "$1" "$2" <<'EOF'
import glob, json, os, re, sys
jobs, prefix = sys.argv[1], sys.argv[2]
for g in sorted(glob.glob(f"{jobs}/{prefix}-*/*__*/verifier/grade.json")):
    job = os.path.basename(g.split("/verifier/")[0].rsplit("/", 1)[0])  # <prefix>-<comp>-<date>-<time>
    comp = re.sub(r"-\d{8}-\d{6}$", "", job)[len(prefix) + 1:]  # (trial dir names are cut short)
    val = ""
    v = os.path.join(os.path.dirname(g), "validation_scores.jsonl")
    if os.path.exists(v):
        lines = [json.loads(x) for x in open(v) if x.strip()]
        val = lines[-1].get("submission_score", "") if lines else ""
    print(comp, json.load(open(g)).get("score"), val)
EOF
}

# ======================================================================================== part 2: the job on another node
if [ "$1" = --client ]; then
    WORK=$2; S=$WORK/secrets; RES=$WORK/results-2.txt; : > "$RES"; PH=$WORK/phases.txt; : > "$PH"
    mapfile -t SRC < "$WORK/src.list"
    LVL=$(basename "$(dirname "${SRC[0]}")")
    FT=(); for s in "${SRC[@]}"; do FT+=("$WORK/tasks/$LVL/$(basename "$s")"); done
    C1=$(basename "${SRC[0]}"); C2=$(basename "${SRC[-1]}")
    ST=/scratch/$USER/dstest-${SLURM_JOB_ID:-$$}
    JOBS=$WORK/jobs; RB=src/benchmarks/mlebench/run_babel.sh
    export DATA_ENV_FILE=$S/mledata.env JOBS_DIR=$JOBS
    trap 'rm -rf "${ST:?}"-*' EXIT
    echo "### Part 2: run_babel.sh on $(hostname -s), data served from $(cat "$WORK/server.host")"
    # phase NAME START: written after the phase; the gap keeps phases apart in the server's log (1 s resolution)
    phase() { echo "$1 $(date +%s) $2" >> "$PH"; sleep 3; }
    same() { local x; x=$(scores "$JOBS" "$1" | grep -E "^($2) "); [ -n "$x" ] && [ "$x" = "$(scores "$JOBS" r | grep -E "^($2) ")" ]; }

    run env STAGE_DATA=0 STAGE_ROOT="$ST-r" JOB_PREFIX=r "$RB" "${SRC[@]}"; echo "$OUT" > "$WORK/run-r.log"
    t "reference: oracle on the tasks read from the shared disk" '[ $RC = 0 ] && [ $(scores "$JOBS" r | wc -l) = ${#SRC[@]} ]'
    echo "    reference scores:"; scores "$JOBS" r | sed 's/^/      /'

    s=$(date +%s); run env STAGE_ROOT="$ST-a" JOB_PREFIX=a "$RB" "${FT[@]}"; phase A "$s"; echo "$OUT" > "$WORK/run-a.log"
    t "A: all tasks downloaded from the server, oracle runs" '[ $RC = 0 ]'
    DETAIL="$(scores "$JOBS" a | tr '\n' ';')"
    t "A: test and validation scores identical to the reference" 'same a "$(IFS="|"; echo "${FT[*]##*/}")"'
    t "A: stage is user-only (700)" '[ "$(stat -c %a "$ST-a")" = 700 ]'

    s=$(date +%s); run env STAGE_ROOT="$ST-a" JOB_PREFIX=a2 "$RB" "$WORK/tasks/$LVL/$C1"; phase A2 "$s"
    t "A2: second run on the node reuses the stage (no download line)" '[ $RC = 0 ] && ! grep -q "stage:" <<< "$OUT"'
    t "A2: same scores" 'same a2 "$C1"'

    mkdir -p "$WORK/variants/old" "$WORK/variants/badpin"
    cp -r "$WORK/tasks/$LVL/$C2" "$WORK/variants/old/"; sed -i '/_sha256 = \|_unpacked_bytes = /d' "$WORK/variants/old/$C2/task.toml"
    cp -r "$WORK/tasks/$LVL/$C1" "$WORK/variants/badpin/"
    sed -i "s/^public_data_sha256 = .*/public_data_sha256 = \"$(printf 0%.0s {1..64})\"/" "$WORK/variants/badpin/$C1/task.toml"
    (umask 077; printf 'MLEDATA_URL=http://%s:1\nMLEDATA_TOKEN=unused\n' "$(cat "$WORK/server.host")" > "$S/down.env")

    s=$(date +%s); run env STAGE_ROOT="$ST-a" JOB_PREFIX=b "$RB" "$WORK/variants/old/$C2"; phase B "$s"
    t "B: task without checksums in task.toml (fetched before this change) runs" '[ $RC = 0 ] && same b "$C2"'

    s=$(date +%s); run env DATA_ENV_FILE="$S/down.env" STAGE_ROOT="$ST-a" JOB_PREFIX=d "$RB" "$WORK/tasks/$LVL/$C1"; phase D "$s"
    t "D: server unreachable, task already staged: runs from the stage" '[ $RC = 0 ] && same d "$C1"'

    run env DATA_ENV_FILE="$S/down.env" STAGE_ROOT="$ST-e" JOB_PREFIX=e "$RB" "$WORK/tasks/$LVL/$C1"
    t "E: server unreachable, task not staged: skipped after retries" '[ $RC != 0 ] && grep -q "^SKIP $C1" <<< "$OUT" && grep -q "attempt 3/3" <<< "$OUT"'
    t "E: nothing half-made left in the stage" '[ -z "$(find "$ST-e" -mindepth 2 -maxdepth 2 -name public 2>/dev/null)" ]'

    s=$(date +%s); run env STAGE_ROOT="$ST-a" JOB_PREFIX=f "$RB" "$WORK/variants/badpin/$C1"; phase F "$s"
    DETAIL="${SECS}s"
    t "F: pinned checksum the server no longer has: skipped at once, says repacked" '[ $RC != 0 ] && grep -q "repacked since" <<< "$OUT" && [ $SECS -lt 20 ]'

    s=$(date +%s)
    CP=(); for i in 1 2; do env STAGE_ROOT="$ST-c" JOB_PREFIX=c$i "$RB" "$WORK/tasks/$LVL/$C1" > "$WORK/run-c$i.log" 2>&1 & CP+=($!); done
    wait "${CP[@]}"; phase C "$s"
    t "C: two concurrent runs on an empty stage both run" 'same c1 "$C1" && same c2 "$C1"'
    t "C: the stage holds one copy" '[ $(find "$ST-c" -mindepth 1 -maxdepth 1 -type d | wc -l) = 2 ]'  # public + val answers

    # Mounts: the agent sees only stage public/ dirs and the grader endpoints, never the validation answers.
    DETAIL=$("$PY" - "$JOBS" "$ST" <<'EOF'
import glob, json, re, sys
jobs, st = sys.argv[1], sys.argv[2]
bad = []
configs = glob.glob(f"{jobs}/*/config.json")
if len(configs) < 6:
    bad.append(f"only {len(configs)} job configs")
for c in configs:
    for m in re.findall(r'"source": *"([^"]*)"', open(c).read()):
        if not (m.endswith("/public") or "/.endpoints/" in m):  # the reference run mounts the shared-disk public/
            bad.append(m)
        if m.startswith(st):
            entry = m.rsplit("/", 1)[0]
            try:
                if "private_val" in open(entry + "/complete").read():
                    bad.append(m)
            except OSError:
                pass
print(" ".join(bad))
EOF
)
    t "mounts: only stage public/ dirs and grader endpoints, never validation answers" '[ -z "$DETAIL" ]'
    exit 0
fi

# ================================================================================================= driver (this node)
WORK=$(realpath -m "$1"); shift
[ ! -e "$WORK" ] || [ -z "$(ls -A "$WORK")" ] || { echo "$WORK exists and is not empty"; exit 2; }
SRC=(); for d in "$@"; do SRC+=("$(realpath "$d")"); done
for d in "${SRC[@]}"; do [ -f "$d/task.toml" ] || { echo "$d: not a task"; exit 2; }; done
mkdir -p "$WORK/p1" && S=$WORK/secrets && mkdir -m 700 "$S"
RES=$WORK/results.txt; : > "$RES"
printf '%s\n' "${SRC[@]}" > "$WORK/src.list"
LVL=$(basename "$(dirname "${SRC[0]}")"); C1=$(basename "${SRC[0]}")
R=$WORK/root P=$WORK/p1 HOST=$(hostname -s) PORT=${PORT:-$(free_port)}
URL=http://$HOST:$PORT
(umask 077
 "$PY" -c 'import secrets; print(secrets.token_urlsafe(32))' > "$S/token"
 printf 'MLEDATA_URL=%s\nMLEDATA_TOKEN=%s\n' "$URL" "$(cat "$S/token")" > "$S/mledata.env"
 printf 'Authorization: Bearer %s\n' "$(cat "$S/token")" > "$S/auth.hdr")   # curl -H @file: off the command line
SRV=; PIDS=()
trap 'kill $SRV "${PIDS[@]}" 2>/dev/null' EXIT
echo "### Part 1: pack, serve, client and proxy on $HOST   (WORK=$WORK)"

# ---------------------------------------------------------------------------------------------------------- pack
run "${DS[@]}" pack "${SRC[@]}" --out "$R"; echo "$OUT" > "$WORK/pack.log"
t "pack runs" '[ $RC = 0 ]'
t "pack: ROOT is owner-only (700) although umask is 022" '[ "$(stat -c %a "$R")" = 700 ]'
DETAIL=$(find "$R" -perm /077 | head -3)
t "pack: every file and dir in ROOT is owner-only" '[ -z "$DETAIL" ]'
DETAIL=$("$PY" - "$R" "${SRC[@]}" <<'EOF'
import hashlib, json, os, sys, tarfile, tomllib
root, srcs = sys.argv[1], sys.argv[2:]
man = json.load(open(f"{root}/manifest.json"))["competitions"]
bad = []
if sorted(man) != sorted(os.path.basename(s) for s in srcs):
    bad.append(f"manifest has {sorted(man)}")
for comp, e in man.items():
    for part in ("public", "val_answers", "task"):
        h = hashlib.sha256(open(f"{root}/{e[part]['path']}", "rb").read()).hexdigest()
        if h != e[part]["sha256"]:
            bad.append(f"{comp} {part}: sha256 differs from manifest")
    with tarfile.open(f"{root}/{e['task']['path']}") as tf:
        names = tf.getnames()
        m = tomllib.loads(tf.extractfile(f"{comp}/task.toml").read().decode())["metadata"]
    for key, part in (("public_data", "public"), ("val_answers", "val_answers")):
        if key in m:
            bad.append(f"{comp}: task.toml still has a local {key} path")
        if (m.get(f"{key}_url"), m.get(f"{key}_sha256"), m.get(f"{key}_unpacked_bytes")) != \
                (e[part]["path"], e[part]["sha256"], e[part]["unpacked_bytes"]):
            bad.append(f"{comp}: task.toml {key} pin differs from manifest")
    if not any(n.startswith(f"{comp}/tests/") for n in names):
        bad.append(f"{comp}: no tests/ in the task archive")
print("; ".join(bad))
EOF
)
t "pack: manifest checksums match the archives; each task.toml pins both archives (url, sha256, size); tests/ packed" '[ -z "$DETAIL" ]'
sha256sum "$R"/data/*/*.tar "$R"/tasks/*/*.tar > "$P/sums"
run "${DS[@]}" pack "${SRC[0]}" --out "$R"
DETAIL=$(sha256sum "$R"/data/*/*.tar "$R"/tasks/*/*.tar | diff - "$P/sums" | head -2)
t "pack again (one competition): identical archives, the others stay in the manifest" \
  '[ $RC = 0 ] && [ -z "$DETAIL" ] && [ $("$PY" -c "import json,sys; print(len(json.load(open(sys.argv[1]))[\"competitions\"]))" "$R/manifest.json") = ${#SRC[@]} ]'

# ---------------------------------------------------------------------------------------------------------- serve
"${DS[@]}" serve --root "$R" --host 0.0.0.0 --port "$PORT" --token-file "$S/token" > "$WORK/server.log" 2>&1 &
SRV=$!; echo "$HOST" > "$WORK/server.host"
for _ in $(seq 30); do grep -q serving "$WORK/server.log" && break; sleep 1; done
t "serve starts" 'kill -0 $SRV && grep -q serving "$WORK/server.log"'
code() { curl -s -o /dev/null -w '%{http_code}' "$@"; }
F=data/$C1/public.tar; SZ=$(stat -c %s "$R/$F")
t "serve: no token -> 401" '[ $(code "$URL/manifest.json") = 401 ]'
t "serve: wrong token -> 401" '[ $(code -H "Authorization: Bearer wrong" "$URL/manifest.json") = 401 ]'
t "serve: non-ASCII Authorization header -> 401 (no crash)" '[ $(code -H $'"'"'Authorization: Bearer \xc3\xa9\xe2\x82\xac'"'"' "$URL/manifest.json") = 401 ]'
t "serve: token -> 200" '[ $(code -H @"$S/auth.hdr" "$URL/$F") = 200 ]'
curl -s -H @"$S/auth.hdr" "$URL/$F" -o "$P/whole"
t "serve: download is byte-identical" 'cmp -s "$P/whole" "$R/$F"'
t "serve: Range bytes=100- -> 206 with the right bytes" \
  '[ $(code -H @"$S/auth.hdr" -r 100- "$URL/$F") = 206 ] && curl -s -H @"$S/auth.hdr" -r 100- "$URL/$F" | cmp -s - <(tail -c +101 "$R/$F")'
t "serve: Range at the end -> 416 with Content-Range */size" \
  'curl -s -D - -o /dev/null -H @"$S/auth.hdr" -H "Range: bytes=$SZ-" "$URL/$F" | tr -d "\r" | grep -q "^Content-Range: bytes \*/$SZ"'
t "serve: Range past the end -> 416" '[ $(code -H @"$S/auth.hdr" -H "Range: bytes=$((SZ + 9))-" "$URL/$F") = 416 ]'
t "serve: HEAD -> 200" '[ "$(curl -s -I -H @"$S/auth.hdr" "$URL/$F" | head -1 | tr -d "\r" | cut -d" " -f2)" = 200 ]'
t "serve: ../ out of ROOT -> 404" '[ $(code -H @"$S/auth.hdr" --path-as-is "$URL/../secrets/token") = 404 ]'
t "serve: encoded %2e%2e out of ROOT -> 404" '[ $(code -H @"$S/auth.hdr" "$URL/data/%2e%2e/%2e%2e/secrets/token") = 404 ]'
ln -s "$S/token" "$R/data/zz-link"; touch "$R/data/zz.part"
t "serve: symlink pointing out of ROOT -> 404" '[ $(code -H @"$S/auth.hdr" "$URL/data/zz-link") = 404 ]'
t "serve: partial .part file -> 404" '[ $(code -H @"$S/auth.hdr" "$URL/data/zz.part") = 404 ]'
t "serve: missing file -> 404" '[ $(code -H @"$S/auth.hdr" "$URL/data/nope.tar") = 404 ]'
rm -f "$R/data/zz-link" "$R/data/zz.part"
head -c 5000 "$R/$F" > "$P/resume"; curl -s -C - -H @"$S/auth.hdr" -o "$P/resume" "$URL/$F"
t "serve: curl -C - resumes a partial download to an identical file" 'cmp -s "$P/resume" "$R/$F"'
t "serve: still running after all of the above" 'kill -0 $SRV'

# ---------------------------------------------------------------------------------------------------------- client
export DATA_ENV_FILE=$S/mledata.env
(umask 077
 printf 'MLEDATA_URL=%s\nMLEDATA_TOKEN=wrong\n' "$URL" > "$S/wrong.env"
 printf 'MLEDATA_URL=%s\n' "$URL" > "$S/nokey.env"
 printf 'MLEDATA_URL=http://%s:1\nMLEDATA_TOKEN=unused\n' "$HOST" > "$S/down.env")
cp "$S/wrong.env" "$S/world.env"; chmod 644 "$S/world.env"
run env DATA_ENV_FILE="$S/none.env" "${DS[@]}" info "$F"
t "client: missing env file -> one-line message" '[ $RC != 0 ] && grep -q "no such env file" <<< "$OUT" && clean_err'
run env DATA_ENV_FILE="$S/world.env" "${DS[@]}" info "$F"
t "client: env file readable by others -> refused" '[ $RC != 0 ] && grep -q "chmod 600" <<< "$OUT"'
run env DATA_ENV_FILE="$S/nokey.env" "${DS[@]}" info "$F"
t "client: env file without MLEDATA_TOKEN -> message" '[ $RC != 0 ] && grep -q "needs MLEDATA_URL and MLEDATA_TOKEN" <<< "$OUT" && clean_err'
run env DATA_ENV_FILE="$S/wrong.env" "${DS[@]}" fetch-tasks --out "$P/t-wrong"
t "client: wrong token -> '401 Unauthorized (check MLEDATA_TOKEN)' at once, no retries" '[ $RC != 0 ] && grep -q "401 Unauthorized" <<< "$OUT" && clean_err && [ $SECS -lt 5 ]'
run env DATA_ENV_FILE="$S/down.env" "${DS[@]}" info "$F"
t "client: server unreachable -> one-line message" '[ $RC != 0 ] && grep -q "^data server" <<< "$OUT" && clean_err'
run "${DS[@]}" info data/nope.tar
t "client: path not on the server -> message" '[ $RC != 0 ] && grep -q "not in the server" <<< "$OUT"'
run "${DS[@]}" info "$F"; read -r SHA BYTES <<< "$OUT"
t "client: info prints sha256 and unpacked size from the manifest" \
  '[ $RC = 0 ] && [ "$SHA" = "$(sha256sum "$R/$F" | cut -d" " -f1)" ] && [ "$BYTES" -gt 0 ]'
mkdir "$P/ref" && tar -xf "$R/$F" -C "$P/ref"
run "${DS[@]}" fetch "$F" --sha256 "$SHA" --dest "$P/f-ok"
t "client: fetch unpacks exactly the archive, no .part left" '[ $RC = 0 ] && diff -rq "$P/ref" "$P/f-ok" >/dev/null && [ ! -e "$P/f-ok.part" ]'
run "${DS[@]}" fetch "$F" --sha256 "$SHA" --dest "$P/f-ok"
t "client: fetch refuses an existing destination" '[ $RC != 0 ] && grep -q exists <<< "$OUT"'
run "${DS[@]}" fetch "$F" --sha256 "$(printf 0%.0s {1..64})" --dest "$P/f-pin"
t "client: pinned checksum the server no longer has -> 'repacked since?' at once" \
  '[ $RC != 0 ] && grep -q "repacked since" <<< "$OUT" && [ $SECS -lt 5 ] && [ ! -e "$P/f-pin" ]'
cp -p "$R/$F" "$P/public.bak"
"$PY" -c 'import sys; f=open(sys.argv[1],"r+b"); f.seek(int(sys.argv[2])//2); b=f.read(1); f.seek(-1,1); f.write(bytes([b[0]^255]))' "$R/$F" "$SZ"
run "${DS[@]}" fetch "$F" --sha256 "$SHA" --dest "$P/f-bad"
cp -p "$P/public.bak" "$R/$F"
t "client: archive corrupted on the server -> 3 tries, then fails, nothing left" \
  '[ $RC != 0 ] && grep -q "attempt 3/3" <<< "$OUT" && [ ! -e "$P/f-bad" ] && [ ! -e "$P/f-bad.part" ]'
FP=(); for i in 1 2 3 4 5 6 7 8; do "${DS[@]}" fetch "$F" --sha256 "$SHA" --dest "$P/f-par$i" > /dev/null 2>&1 & FP+=($!); done
wait "${FP[@]}"  # (a bare wait would wait for the server too)
DETAIL=$(for i in 1 2 3 4 5 6 7 8; do diff -rq "$P/ref" "$P/f-par$i" >/dev/null 2>&1 || echo -n "$i "; done)
t "client: 8 fetches at once all complete and identical" '[ -z "$DETAIL" ]'
run "${DS[@]}" fetch-tasks --out "$WORK/tasks"; echo "$OUT" > "$WORK/fetch-tasks.log"
DETAIL=$(for s in "${SRC[@]}"; do c=$(basename "$s"); d=$WORK/tasks/$LVL/$c
    grep -q '^public_data_sha256 = ' "$d/task.toml" 2>/dev/null && [ -d "$d/tests" ] && diff -rq "$s/tests" "$d/tests" >/dev/null \
      || echo -n "$c "; done)
t "client: fetch-tasks gets every task, pinned, with the same tests/" '[ $RC = 0 ] && [ -z "$DETAIL" ]'
TT=$(ls "$R"/tasks/*/"$C1".tar); cp -p "$TT" "$P/task.bak"; head -c 20000 "$P/task.bak" > "$TT"
echo marker > "$WORK/tasks/$LVL/$C1/MARKER"
run "${DS[@]}" fetch-tasks "$C1" --out "$WORK/tasks"
cp -p "$P/task.bak" "$TT"
t "client: fetch-tasks with a broken download keeps the old task, leaves no temp dir" \
  '[ $RC != 0 ] && [ -f "$WORK/tasks/$LVL/$C1/MARKER" ] && [ "$(ls -A "$WORK/tasks")" = "$LVL" ]'
run "${DS[@]}" fetch-tasks "$C1" --out "$WORK/tasks"
OLD=$(ls -d "$WORK/tasks/$LVL/.$C1.old-"* 2>/dev/null | head -1)
t "client: fetch-tasks replaces a task, keeping the previous copy aside" \
  '[ $RC = 0 ] && [ ! -e "$WORK/tasks/$LVL/$C1/MARKER" ] && [ -f "$OLD/MARKER" ]'
[ -n "$OLD" ] && rm -rf "${OLD:?}"

# ---------------------------------------------------------------------------------------------------------- proxy
UPP=$(free_port)
cat > "$P/upstream.py" <<'EOF'
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
class H(BaseHTTPRequestHandler):
    def _answer(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        out = json.dumps({"data": [{"id": "fake"}], "path": self.path, "auth": self.headers.get("Authorization"),
                          "body": json.loads(body) if body else None}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
    do_GET = do_POST = _answer
    def log_message(self, *a): pass
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
EOF
"$PY" "$P/upstream.py" "$UPP" & PIDS+=($!)
(umask 077; printf 'FAKE_BASE_URL=http://127.0.0.1:%s/v1\nFAKE_API_KEY=test-key-not-secret\n' "$UPP" > "$S/llm.env")
PP=$(free_port)
MAX_GEN_TOKENS=77 "$PY" -m src.relay.local_proxy --port "$PP" --env-file "$S/llm.env" --prefix FAKE --ready-file "$P/ready" \
    > "$P/proxy.log" 2>&1 & PIDS+=($!)
for _ in $(seq 20); do [ -s "$P/ready" ] && break; sleep 0.5; done
t "proxy: writes its ready file once listening" '[ -s "$P/ready" ]'
J=$(curl -s "http://127.0.0.1:$PP/v1/models")
t "proxy: adds the key upstream (the agent sends none)" '[ "$("$PY" -c "import json,sys; print(json.loads(sys.argv[1])[\"auth\"])" "$J")" = "Bearer test-key-not-secret" ]'
J=$(curl -s -H 'Content-Type: application/json' -d '{"messages":[]}' "http://127.0.0.1:$PP/v1/chat/completions")
t "proxy: request without a limit gets max_tokens=MAX_GEN_TOKENS" '[ "$("$PY" -c "import json,sys; print(json.loads(sys.argv[1])[\"body\"][\"max_tokens\"])" "$J")" = 77 ]'
J=$(curl -s -H 'Content-Type: application/json' -d '{"messages":[],"max_tokens":5}' "http://127.0.0.1:$PP/v1/chat/completions")
t "proxy: a request's own max_tokens is kept" '[ "$("$PY" -c "import json,sys; print(json.loads(sys.argv[1])[\"body\"][\"max_tokens\"])" "$J")" = 5 ]'
run timeout 20 "$PY" -m src.relay.local_proxy --port "$PP" --env-file "$S/llm.env" --prefix FAKE --ready-file "$P/ready2"
t "proxy: port held by another process -> exits with a one-line message, no ready file" \
  '[ $RC = 1 ] && grep -q "cannot listen" <<< "$OUT" && clean_err && [ ! -e "$P/ready2" ]'
# agent_babel.sbatch's own proxy start-up, as written there, with its first port held by another process
LOOP=$(sed -n '/^  PROXY=$/,/remote model reachable/p' src/benchmarks/mlebench/slurm/agent_babel.sbatch)
run timeout 300 bash -c "log() { echo \"\$*\"; }; JOBS_DIR=$P TAG=loop MAX_GEN_TOKENS=77 LLM_ENV_FILE=$S/llm.env \
    LLM_PREFIX=FAKE PORT=$PP; $LOOP
    echo FINAL \$PORT; kill -0 \$PROXY && echo ALIVE"
t "agent_babel.sbatch: proxy start-up moves off a port held by another process and comes up" \
  '[ -n "$LOOP" ] && grep -q "trying another" <<< "$OUT" && grep -q ALIVE <<< "$OUT" && ! grep -q "FINAL $PP$" <<< "$OUT" && [ ! -e "$P/proxy-loop.ready" ]'
kill "${PIDS[@]}" 2>/dev/null; PIDS=()

# ====================================================================================== part 2 (and 3): Slurm jobs
echo "### Part 2: oracle runs in a Slurm job on another node (and Part 3: agent sweep, if SWEEP=1); waiting"
# shellcheck disable=SC2086
sbatch --wait --parsable --job-name=ds-test $SBATCH_ARGS --cpus-per-task=8 --mem=32G --time=02:00:00 \
    --exclude="$HOST" --output="$WORK/part2-%j.out" "$0" --client "$WORK" > "$WORK/part2.jobid" &
J2=$!
if [ "${SWEEP:-0}" = 1 ]; then
    sbatch --wait --parsable --job-name=ds-test-sweep $SBATCH_ARGS --time=03:00:00 --exclude="$HOST" \
        --output="$WORK/part3-%j.out" \
        --export=ALL,TASKS="$WORK/tasks/$LVL/$C1",SWEEP_NAME=dstest,N_ATTEMPTS=1,MAX_ITERATIONS="${MAX_ITERATIONS:-20}",DATA_ENV_FILE="$S/mledata.env" \
        src/benchmarks/mlebench/slurm/agent_babel_remote.sbatch > "$WORK/part3.jobid" &
    J3=$!
fi
wait $J2
[ -f "$WORK/results-2.txt" ] && cat "$WORK/results-2.txt" >> "$RES" || fail "part 2 job ran" "see $WORK/part2-*.out"
# What the server sent during each phase (its log is local here, so it is complete)
"$PY" - "$WORK/server.log" "$WORK/phases.txt" "${#SRC[@]}" <<'EOF' | while IFS='|' read -r st name; do [ "$st" = PASS ] && pass "$name" || fail "$name"; done
import re, sys, time
log, phases, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
year = time.localtime().tm_year
gets = []
for line in open(log):
    m = re.match(r"\[(\d\d-\d\d \d\d:\d\d:\d\d)\] \S+ \"GET (\S+)", line)
    if m:
        gets.append((time.mktime(time.strptime(f"{year}-{m[1]}", "%Y-%m-%d %H:%M:%S")), m[2]))
ph = {}
for line in open(phases):
    name, end, start = line.split()
    ph[name] = (int(start), int(end))
def count(name, pred):
    s, e = ph[name]
    return sum(1 for t, p in gets if s - 1 <= t <= e + 1 and pred(p))
data = lambda p: p.startswith("/data/")
man = lambda p: p == "/manifest.json"
checks = [
    ("A", lambda: count("A", data) == 2 * n, f"server: A downloaded each archive once ({2 * n})"),
    ("A2", lambda: count("A2", lambda p: True) == 0, "server: A2 (reuse) asked nothing of the server"),
    ("B", lambda: count("B", man) >= 1 and count("B", data) == 0, "server: B (old task) asked for its checksums, downloaded nothing"),
    ("F", lambda: count("F", data) == 0, "server: F (wrong pin) downloaded nothing"),
    ("C", lambda: count("C", data) == 2, "server: C (two concurrent runs) downloaded each archive once"),
]
for key, ok, name in checks:
    print(f"{'PASS' if key in ph and ok() else 'FAIL'}|{name}")
EOF
if [ -n "${J3:-}" ]; then
    echo "    (waiting for the agent sweep)"; wait $J3
    O=$(ls "$WORK"/part3-*.out 2>/dev/null | head -1)
    SW=$WORK/tasks/sweeps/dstest
    t "sweep: the job's proxy came up on a port of its own and reached the model" 'grep -q "remote model reachable" "$O"'
    t "sweep: public data downloaded from the server into the node stage" 'grep -q "^=== .* $C1  public=/scratch/.*/public" "$O" && grep -q "stage: .*-> /scratch/" "$O"'
    t "sweep: the agent ran and the attempt was graded" '[ -n "$(find "$SW" -path "*__*/verifier/grade.json" 2>/dev/null | head -1)" ]'
    echo "    (sweep: $(cat "$SW"/*.validate.jsonl 2>/dev/null | wc -l) validate calls graded on the host; 0 is possible in a short run)"
fi
kill $SRV 2>/dev/null; SRV=
DETAIL=$(grep -rlF -f "$S/token" "$WORK" --exclude-dir=secrets 2>/dev/null | head -3)
t "the token appears in no file outside WORK/secrets (logs, job configs, tasks)" '[ -z "$DETAIL" ]'
echo
echo "### $(grep -c ^PASS "$RES") passed, $(grep -c ^FAIL "$RES") failed   (all lines: $RES)"
grep ^FAIL "$RES"
! grep -q ^FAIL "$RES"
