"""The production launch sequence of an MSL lab run (docs/port/README.md "Production sequence"), as one CLI:

    python -m src.serve up inference|experience|trainer|train|dispatch|all [--dry-run]
    python -m src.serve down dispatch|algorithm|trainer|experience|inference|all [--services] [--drain]
    python -m src.serve status [--json]

Stages, each health-gated before the next: inference (pool + fleet + harness prerequisites) -> experience (service +
run) -> trainer (lend + trainer engine + trainer algorithm) -> train (register + wait for ready experiences) ->
dispatch (the simulated users). Shell wrappers: scripts/serve/{up,down}_*.sh, status.sh; launch_lab.sh delegates here.
"""
