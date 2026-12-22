"""SPOOL_LOSS_NORM=experiment (src/platoon_spool/workflow.py): each datum carries its experiment (NORM_GROUP_KEY) and
platoon weights the trained batch with MSL's per-experiment normalization (platoon-loss-weights.patch,
PLATOON_EXPERIMENT_NORM), weights = mask / (G * N_e) and advantages = A * weights, so the backend's sum over datums equals miles'
reduction: a token mean per rollout_id (= experiment, rollout_mask_sums) summed over the batch and divided by the
global batch size G. The exact identity against miles' own reducer and loss is tested on the backend side
(miles-tinker-msl, tests/fast/tinker/test_tinker_losses.py::test_per_experiment_normalization_matches_miles_rollout_means)."""
import random

import pytest

from test_platoon_spool import stub_miles  # noqa: F401  (fixture)
from test_spool_accum import COMP, make_exp, sr  # noqa: F401  (sr: fixture)


def seg(sid, n_resp, prompt_len=3):
    return [{"id": sid, "prompt_token_ids": list(range(prompt_len)), "response_token_ids": [7] * n_resp,
             "response_logprobs": [-0.1] * n_resp}]


def test_experiment_norms_are_miles_rollout_mask_sums():
    from src.platoon_spool.workflow import experiment_norms
    batch = [seg("a1", 4), seg("b1", 6), seg("a2", 2), seg("c1", 5)]
    episode = {"a1": "A", "a2": "A", "b1": "B", "c1": "C"}
    norms = experiment_norms(batch, lambda s: episode[s[0]["id"]], divisor=8)
    assert norms == {"a1": 1 / (8 * 6), "a2": 1 / (8 * 6), "b1": 1 / (8 * 6), "c1": 1 / (8 * 5)}


def test_weighted_datum_sum_is_the_per_experiment_token_mean():
    """sum over datums of sum_t w_t x_t == (1/G) sum_s (1/N_e(s)) sum_t mask_t x_t (miles' sum_of_sample_mean with
    rollout_mask_sums, divided by G), for any per-token x (the PG term's and the KL term's alike)."""
    from src.platoon_spool.workflow import experiment_norms, normalize_datum_dict, segment_datum_dict
    rng = random.Random(0)
    episode = {"s0": "A", "s1": "A", "s2": "B", "s3": "A", "s4": "C"}
    batch = [seg(k, rng.randint(1, 6), prompt_len=rng.randint(1, 4)) for k in episode]
    G = 8
    norms = experiment_norms(batch, lambda s: episode[s[0]["id"]], divisor=G)
    datums = [normalize_datum_dict(segment_datum_dict(s, 1.0, 1), norms[s[0]["id"]]) for s in batch]
    xs = [[rng.uniform(-2, 2) for _ in d["loss_fn_inputs"]["mask"]] for d in datums]
    weighted = sum(w * x for d, x in zip(datums, xs) for w, x in zip(d["loss_fn_inputs"]["weights"], x))
    n_e = {}
    for d, s in zip(datums, batch):
        n_e[episode[s[0]["id"]]] = n_e.get(episode[s[0]["id"]], 0) + sum(d["loss_fn_inputs"]["mask"])
    miles = sum(sum(m * x for m, x in zip(d["loss_fn_inputs"]["mask"], x)) / n_e[episode[s[0]["id"]]]
                for d, s, x in zip(datums, batch, xs)) / G
    assert weighted == pytest.approx(miles)
    for d in datums:   # advantages carry the same normalization, on the trained tokens only
        li = d["loss_fn_inputs"]
        assert li["advantages"] == pytest.approx(li["weights"])


def test_experiment_weights_equal_experiment_norms():
    from src.platoon_spool.workflow import experiment_norms, experiment_weights
    batch = [seg("a1", 4), seg("b1", 6), seg("a2", 2), seg("c1", 5)]
    episode = {"a1": "A", "a2": "A", "b1": "B", "c1": "C"}
    norms = experiment_norms(batch, lambda s: episode[s[0]["id"]], divisor=4)
    w = experiment_weights([[1] * len(s[0]["response_token_ids"]) for s in batch], [episode[s[0]["id"]] for s in batch])
    assert w == pytest.approx([norms[s[0]["id"]] for s in batch])


def test_workflow_needs_the_experiment_norm_platoon(sr, stub_miles, monkeypatch):
    from src.platoon_spool.workflow import SpoolWorkflow
    monkeypatch.delenv("PLATOON_EXPERIMENT_NORM", raising=False)
    with pytest.raises(RuntimeError, match="PLATOON_EXPERIMENT_NORM"):
        SpoolWorkflow(lab=sr.LC, persist=False, datum_form="dict", loss_norm="experiment")
    with pytest.raises(ValueError):
        SpoolWorkflow(lab=sr.LC, persist=False, datum_form="dict", loss_norm="token")


def test_trained_batch_is_normalized_like_the_miles_adapter(sr, stub_miles, monkeypatch):
    """Datums carry their experiment and raw advantages; weighting the trained batch (experiment_weights, what the
    platoon patch does) gives 1/(G * N_e) with N_e the experiment's loss-mask total in that batch
    (generate_rollout's rollout_ids -> rollout_mask_sums)."""
    from src.platoon_spool.workflow import NORM_GROUP_KEY, SpoolWorkflow, experiment_weights, normalize_datum_dict
    monkeypatch.setenv("PLATOON_EXPERIMENT_NORM", "1")
    root = sr._root
    for i, (t, x) in enumerate([(0, 0.55), (1, 0.25), (2, 0.45), (1, 0.65)]):
        make_exp(root, f"{COMP}__{i}", t, x)
    ready = sr._lab_accum_eligible(set(), 0)
    batch = sr._select(ready, 3, 0)
    wf = SpoolWorkflow(lab=sr.LC, persist=False, datum_form="dict", loss_norm="experiment")
    claims = [wf.claim_datum() for _ in range(3)]
    assert [c[0][0]["id"] for c in claims] == [s[0]["id"] for s, _ in batch]
    samples = [sr._to_sample(s, a, wf.queue.episode(s), i) for i, (s, a) in enumerate(batch)]
    totals = {}
    for smp in samples:
        totals[smp.rollout_id] = totals.get(smp.rollout_id, 0) + sum(smp.loss_mask)
    ds = [c[2] for c in claims]
    for d, (_, adv, _) in zip(ds, claims):   # raw advantages until the batch is weighted
        li = d["loss_fn_inputs"]
        assert "weights" not in li and li["advantages"] == pytest.approx([m * adv for m in li["mask"]])
    scales = experiment_weights([d["loss_fn_inputs"]["mask"] for d in ds],
                                [d["loss_fn_inputs"][NORM_GROUP_KEY][0] for d in ds])
    for (seg_, adv, d), smp, sc in zip(claims, samples, scales):
        normalize_datum_dict(d, sc)
        li = d["loss_fn_inputs"]
        expected = 1.0 / (3 * totals[smp.rollout_id])
        assert li["weights"] == pytest.approx([m * expected for m in li["mask"]])
        assert li["advantages"] == pytest.approx([m * adv * expected for m in li["mask"]])


def test_platoon_patch_weights_the_trained_batch():
    """The patched platoon (PLATOON_EXPERIMENT_NORM) computes experiment_weights over the datums it sends; run with
    the platoon-msl venv's python (skipped where platoon is not importable or not patched)."""
    pytest.importorskip("platoon"); pytest.importorskip("tinker")
    import torch
    import tinker
    step = pytest.importorskip("platoon.train.step.step")
    if not hasattr(step, "msl_experiment_norm"):
        pytest.skip("platoon without docs/port/platoon-loss-weights.patch")
    from src.platoon_spool.workflow import NORM_GROUP_KEY, experiment_weights
    masks = [[0, 1, 1, 0], [1, 1, 1, 1], [0, 0, 1, 1]]
    groups = [5, 7, 5]
    advs = [0.5, -1.0, 0.25]
    orig = [tinker.Datum(model_input=tinker.ModelInput.from_ints([1, 2, 3, 4]), loss_fn_inputs={
        "target_tokens": tinker.TensorData.from_torch(torch.tensor([2, 3, 4, 5])),
        "mask": tinker.TensorData.from_torch(torch.tensor(m, dtype=torch.float32)),
        "advantages": tinker.TensorData.from_torch(torch.tensor(m, dtype=torch.float32) * a),
        NORM_GROUP_KEY: tinker.TensorData.from_torch(torch.tensor([g]))}) for m, g, a in zip(masks, groups, advs)]
    sent = [tinker.Datum(model_input=d.model_input, loss_fn_inputs={k: v for k, v in d.loss_fn_inputs.items()
                                                                  if k not in ("mask", NORM_GROUP_KEY)}) for d in orig]
    step.msl_experiment_norm(orig, sent)
    for d, m, sc, a in zip(sent, masks, experiment_weights(masks, groups), advs):
        assert d.loss_fn_inputs["weights"].to_torch().tolist() == pytest.approx([x * sc for x in m])
        assert d.loss_fn_inputs["advantages"].to_torch().tolist() == pytest.approx([x * a * sc for x in m])
