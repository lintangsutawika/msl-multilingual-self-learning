"""MSL-owned infrastructure (docs/port/infra-ownership.md): the SGLang pool (pool/), the batch-job launcher
(launch/), the trainer-engine job (trainer_job/), the weight pusher (weights/) and the sandbox fleet (fleet/).
Stdlib only, package-relative imports: the pool's node agent runs from the repo inside the SGLang image
(python -m src.infra.pool.agent, PYTHONPATH = the repo root)."""
