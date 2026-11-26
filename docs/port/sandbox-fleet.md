# Remote sandboxes: MSL trials on a sandbox-host fleet

Before the port, every trial pod ran on the rollout node itself (`SANDBOX=hpcsb`), so a node's cores capped us at about
8 lab rounds. Now `HpcSandboxEnvironment` (`src/sandbox/hpc_sandbox_env.py`) can place its pods on a **fleet** of
rt_HC CPU jobs running harnessforge's `sandboxhost` daemon (the same fleet machinery MHO uses: `~/sandbox-server.md`).
The trial does not change: harbor, the dispatcher, the agent, grading and the spool all work as before. Only where the
pod runs changes.

```
 CLIENT (rollout job: SGLang + forwarder + dispatcher + harbor processes)        SANDBOX HOST i (rt_HC job)
 harbor run ... -e src.sandbox.hpc_sandbox_env:HpcSandboxEnvironment            python -m harnessforge.sandboxhost serve
   start/exec/upload/download/stop ------------- TCP, HMAC token ----------->   PodSingularityProvider -> pod
   UpstreamRelay (one per harbor process) <------ dial-back per model call --   pod 127.0.0.1:18080 -> host socket
     -> forwarder unix socket (llm.sock) -> SGLang; spool                       exec env: http://llm:39317
                                                                                  rewritten to http://127.0.0.1:18080
```

## Interface

| what | value |
|---|---|
| `HPCSB_FLEET_SPEC` | path of a fleet spec JSON. Set: pods go to the fleet. Unset: all pods are local (the old behaviour). |
| `HPCSB_LOCAL_SLOTS` | default 0. With a fleet, up to this many pods of the batch job stay on the local node (a node-wide flock count, held for the pod's life). The rest go to the fleet. |
| `HPCSB_PLACE_TIMEOUT_S` | default 3600. How long a start waits for a free fleet slot. harbor's environment-start timeout (600 s) applies too, so size the fleet so that this wait is not needed. |
| `HPCSB_MAX_STARTING` | the client-side start cap. dispatch.py's default is 32 with a fleet and 8 without. Each host also caps its own starts (`provider_options.max_starting`). |
| spec template | `configs/sandboxhost/msl-fleet.json` (fleet_id `sbh-msl`, 16 hosts x 4 slots, rt_HC, 72 h). Smoke test: `configs/sandboxhost/msl-fleet-smoke.json` (`sbh-msl-smoke`, 2 x 2, 6 h). |
| control | `scripts/sandbox_fleet.sh start|status|wait|drain|stop <spec>` (login-node safe). |
| infra marker | `<trial dir>/infra_failure.json`. The trainer skips these trials (`spool_rollout._infra_failed`). |

Everything else (`SANDBOX=hpcsb`, `HPCSB_UPSTREAMS=llm=<sock>@39317`, `HPCSB_PREPARED_DIR`, `HPC_SANDBOX_IMAGE_CACHE`,
`AGENT_URL=http://llm:39317`) is the same as for local pods. `scripts/rollout.sh` needs no change: export
`HPCSB_FLEET_SPEC` (and optionally `HPCSB_LOCAL_SLOTS`) in the job's environment (`qsub -V`, or `-v`) and raise
`DISPATCH_MAX_CONCURRENT` to the fleet's capacity, which is `hosts x slots_per_host + HPCSB_LOCAL_SLOTS`.

## Running a fleet

```bash
cd ~/msl-port-sandbox   # or wherever the repo is
cp configs/sandboxhost/msl-fleet.json configs/sandboxhost/msl-fleet-<run>.json  # set fleet_id sbh-msl-<run>, hosts
scripts/sandbox_fleet.sh start  configs/sandboxhost/msl-fleet-<run>.json        # qsubs mslsbh-sbh-msl-<run>-<i>
scripts/sandbox_fleet.sh wait   configs/sandboxhost/msl-fleet-<run>.json        # until every host answers pings
scripts/sandbox_fleet.sh status configs/sandboxhost/msl-fleet-<run>.json        # jobs, addr, active/slots, load
# ... run the rollout job with HPCSB_FLEET_SPEC=$PWD/configs/sandboxhost/msl-fleet-<run>.json ...
scripts/sandbox_fleet.sh stop   configs/sandboxhost/msl-fleet-<run>.json        # STOP file, qdel after 330 s grace
```

- State: `~/hf-dev/sandboxhosts/state/<fleet_id>/` (fleet.json, `token` (0600, never print it), `hosts/<i>.json`
  rewritten every 10 s, `logs/host<i>.log` (written by PBS only when the job ends), STOP/DRAIN files).
- `start` is idempotent. Running it again resubmits only missing or dead host indices, so it also replaces a dead
  host. Clients pick up a new host within seconds.
- `drain --host I [--replace]` retires one host without losing its running trials.
- Fleets of other projects (`sbh-grpo`, `sbh-ink`, `sbh-ckpt`, `sbh-dppo2`, `sbh-toy`) use the same state root. Use
  only `sbh-msl*` ids.

### Sizing

A lab round runs `LAB_K` (or `LAB_M`) sub-agents at once, each training ML models, with `LAB_MEMORY_MB` = 64 GB. That is
much heavier than MHO's one-agent pods (96 per host). rt_HC gives 32 cores and about 320 GB, hence 4 slots per host.
16 hosts give 64 rounds in flight, 8 times what one rollout node gave. The memory limit is the hpc-sandbox PSS
watchdog (`memory_mb` of the spec), not a cgroup, so over-packing a host slows everything rather than failing cleanly.

## What happens in a trial (remote pod)

1. **Placement.** `start()` takes a local slot if `HPCSB_LOCAL_SLOTS` has one free. Otherwise
   `src/sandbox/fleet_client.py` asks each live host how many slots it has free and starts the pod on one chosen at
   random, weighted by free slots. A full or unreachable host is skipped, and starts wait while every host is full.
2. **Spec.** It is the same as a local pod: the prepared SIF (`HPCSB_PREPARED_DIR/<sig>.sif`, read in place on
   /groups, not staged to the client node's disk), workdir, Dockerfile ENV, `memory_mb`, and labels (`harbor`,
   `pbs_job`, `msl.session`). Options sent: fakeroot, pod_users (subids), timeouts, output limit, image_cache
   (`HPC_SANDBOX_IMAGE_CACHE` when on /groups). Images and mounts on node-local paths are refused: nothing is mirrored.
3. **Setup** runs over the wire, unchanged: Dockerfile RUN steps not in the prepared image, COPYs (uploads from the
   task dir on this node, including `score_key`), `environment/files`, CMD/ENTRYPOINT in the background, the sudo
   bridge, `/logs` permissions, and harbor's agent install (OpenHands SDK 1.62, lab runner, `experiments`, the validate
   wrapper).
4. **Model calls.** `HPCSB_UPSTREAMS` names the forwarder's unix socket. The host makes its own socket for it and
   relays each connection over TCP to the `UpstreamRelay` that this harbor process runs (token-authenticated
   dial-back), which connects it to `llm.sock`. Inside the pod the fleet exposes the upstream at
   `127.0.0.1:18080`, and the pod's `/etc/hosts` is read-only (no `llm` alias can be added). So for a fleet pod the
   env rewrites `http://llm:39317` to `http://127.0.0.1:18080` in every `exec`'s environment and command (harbor
   passes `LLM_BASE_URL` to the agent through the exec env). The session path is unchanged, so the forwarder files
   calls under the same session ids `<trial>-p<phase>e<k>`. Anything that hard-codes `llm:39317` in a file inside
   the pod, and does not get it from the environment, will not resolve.
5. **End.** The agent's logs and trajectory are downloaded and `tests/` is uploaded and run, all through the same
   calls. Then the pod is stopped. If the harbor process dies without stopping it, the host stops it after
   `lease_s` (900 s) without a renewal. The client renews every 60 s.

## Failures

- **Host death** (its job ended or was killed, its node went away, or the fleet was stopped): the TCP connection of the
  long agent `exec` breaks, or no heartbeat arrives for 40 s. Every call then raises `SandboxInfraError`, and the env
  writes `<trial dir>/infra_failure.json`. harbor records the exception in result.json. The trainer's
  `_infra_failed()` drops the trial in both the lab path and the non-lab path. The trial is excluded and never
  scored 0. Calls already captured in the spool for that trial are not trained on.
- A host that is unreachable at start is avoided for 60 s, and the start goes to another host.
- `stop` of the fleet under a running rollout turns every remote trial into an infra failure. Drain instead.

## Gotchas

- **umask 022 on the host jobs (required).** ABCI batch jobs default to umask 027, and the daemon then writes each
  pod's `/etc/resolv.conf` and `/etc/hosts` as 0640. The task's unprivileged `agent` user cannot read them, so
  every name lookup fails (`curl: (6) Could not resolve host: astral.sh` in harbor's agent install). The specs set
  `"launcher": {"extra_args": ["-W", "umask=022"]}`. MHO never hit this because its agents run as root. Root
  inside the pod cannot fix the files, because they are read-only bind mounts.
- **Reservation capacity.** rt_HC slots in R9920261300 are capped (`njobs_rt_HC`, 606 in total, shared with other
  users). When the cap is reached, host jobs wait in Q with "Insufficient amount of resource: njobs_rt_HC". Check
  with `qstat -f -w <job> | grep comment`.
- **Shared paths only.** The prepared images (`/groups/gai51740/aci18914wh/msl/hpc-sandbox-images/prepared`), the image
  cache, the fleet state dir and the harnessforge checkout must be visible to every node (`/groups`, `$HOME`).
- **Two venvs.** The hosts run `~/hf-dev/remote-sandboxes/venv` (Python 3.12, platoon 0.6, hpc-sandbox 0.5.1) with
  `harnessforge_src` = `~/hf-dev/train/harnessforge-dppo/src`. That checkout belongs to MHO, so do not edit it. The
  client imports only `harnessforge.sandboxhost.{wire,net,fleet}` (stdlib-only) from the same checkout. That way the
  client and the hosts always speak the same protocol, and our harbor venv needs no platoon.
- **python3 in the image.** The sudo bridge needs `python3` in the task image, as it does for local pods. All
  MLE-Dojo images have it.
- **Secrets on the wire.** Uploads (including `score_key`) and the exec environment (the relay secret as
  `LLM_API_KEY`) cross the cluster network in plaintext TCP, authenticated by the fleet token. This is the same as
  MHO.
- **PBS logs** appear only when a host job ends. Watch `hosts/<i>.json` (`status`) instead.
- **No daemon change was needed.** The fleet's pods have fixed route ports (18080...), no host aliases and a read-only
  `/etc/hosts`. The URL rewrite handles that on the client side. A daemon option for `hosts`/`upstream_ports`
  (hpc_sandbox's PodSpec already has both) would let the in-pod URL stay `llm:39317`. That would be a small
  harnessforge change, but it was not needed.

## Smoke test (2026-11-27)

Fleet `sbh-msl-smoke` (2 rt_HC hosts x 2 slots). The client was one 1-GPU rt_HG job: SGLang Qwen3.5-9B, forwarder and
dispatcher, `DISPATCH_LAB=1 LAB_K=2 LAB_M=2 LAB_EXP_MAX_ITER=25`. Script: `scripts/hpcsb/fleet_smoke.sh`.

- `scripts/hpcsb/fleet_probe.py` passed from the client node to the host on another node: exec, upload/download
  round trip, dial-back to a unix socket, and `http://llm:39317` rewritten to the route.
- Lab rounds `playground-series-s3e1` and `tabular-playground-series-aug-2022` (runs/port-sandbox-smoke) ran
  pods on the host, with 46 s for a cold start and 1.2 s once warm. All 8 sessions `<trial>-p{1,2}e{1,2}` were in
  the spool (25 calls each). There were 9 validate results, all with verified signatures (`scores_signed`). The
  store records were in `agent/trajectory.json`, the verifier ran, and result.json was written. Trainer
  `_lab_eligible`: 13 segments.
- Host kill (runs/port-sandbox-kill): `qdel -W force` of the host during phase 1. The client lost the connection at
  once (`SandboxLostError ... WireError: connection closed`). result.json has `SandboxInfraError`,
  `infra_failure.json` was written, the dispatcher logged `INFRA FAILURE (sandbox lost; excluded)` 8 s after the
  kill, and the trainer skipped the round (0 segments).
