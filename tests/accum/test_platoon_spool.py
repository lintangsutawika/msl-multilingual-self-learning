"""SpoolWorkflow (src/platoon_spool/workflow.py): one segment = one datum, token for token the MILES Sample shifted by one
(mask, logprobs, advantage on the model's own tokens), the version map (+1), claims in the MILES batch order with the
advantage frozen at claim; platoon's own trajectory_to_data gives the same datum (when platoon is importable)."""
import enum, json, sys, types

import pytest

from test_spool_accum import COMP, make_exp, sr  # noqa: F401  (sr: fixture)


class _Sample:
    class Status(enum.Enum):
        COMPLETED = "completed"
        TRUNCATED = "truncated"

    def __init__(self, **kw):
        self.__dict__.update(kw)


@pytest.fixture
def stub_miles(monkeypatch):
    for name in ("miles", "miles.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    t = types.ModuleType("miles.utils.types")
    t.Sample = _Sample
    monkeypatch.setitem(sys.modules, "miles.utils.types", t)


def condensed(trial, v=(3, 2, None, 5)):
    """Two segments: 3 extending calls (versions 3, 2, None), then a condensed restart (version 5)."""
    out, prompt = [], [1, 2, 3]
    for i in range(3):
        out.append({"id": f"{trial}-{i}", "trial": trial, "ts": i, "prompt_token_ids": list(prompt),
                    "response_token_ids": [10 + i, 20 + i], "response_logprobs": [-0.1 * (i + 1), -0.05],
                    "ids_logprobs_aligned": True, "weight_version": v[i]})
        prompt = prompt + [10 + i, 20 + i, 99, 98]
    out.append({"id": f"{trial}-3", "trial": trial, "ts": 3, "prompt_token_ids": [7, 7, 7],
                "response_token_ids": [40], "response_logprobs": [-0.4], "ids_logprobs_aligned": True,
                "weight_version": v[3]})
    return out


def check_datum_vs_sample(d: dict, s, adv: float):
    toks = s.tokens
    p0 = len(toks) - s.response_length
    mask = [0] * p0 + s.loss_mask
    lps = [0.0] * p0 + s.rollout_log_probs
    li = d["loss_fn_inputs"]
    assert d["model_input"] == toks[:-1] and li["target_tokens"] == toks[1:]
    assert li["mask"] == [float(x) for x in mask[1:]]
    assert li["logprobs"] == lps[1:]
    assert li["advantages"] == [adv if m else 0.0 for m in mask[1:]] and s.reward == adv


def test_datum_is_sample_shifted(sr, stub_miles):
    from src.lab_credit.spool import segments
    from src.platoon_spool.workflow import segment_datum_dict, segment_version
    segs = segments(condensed("t"))
    assert [len(s) for s in segs] == [3, 1]
    for seg in segs:
        s = sr._to_sample(seg, 0.37, 0, 0)
        d = segment_datum_dict(seg, 0.37, segment_version(seg, sr.LAB_CFG, 99))
        check_datum_vs_sample(d, s, 0.37)
    assert segment_version(segs[0], sr.LAB_CFG, 99) == 3                     # min known version 2, +1
    assert segment_version([dict(segs[0][2])], sr.LAB_CFG, 99) == 99          # no version: the current one
    with pytest.raises(ValueError):
        segment_datum_dict([segs[0][0], segs[1][0]], 0.1, 1)                  # not a segment


def test_queue_claims_in_batch_order_and_freezes(sr, stub_miles):
    from src.platoon_spool.workflow import SpoolWorkflow
    root = sr._root
    for i, (t, x) in enumerate([(0, 0.55), (1, 0.25), (2, 0.45), (1, 0.65)]):
        make_exp(root, f"{COMP}__{i}", t, x)
    ready = sr._lab_accum_eligible(set(), 0)
    batch = sr._select(ready, 3, 0)
    wf = SpoolWorkflow(lab=sr.LC, persist=False, datum_form="dict")
    claims = [wf.claim_datum() for _ in range(3)]
    assert [c[0][0]["id"] for c in claims] == [s[0]["id"] for s, _ in batch]
    assert [c[1] for c in claims] == [a for _, a in batch]
    for (seg, adv, d) in claims:
        check_datum_vs_sample(d, sr._to_sample(seg, adv, 0, 0), adv)
        assert d["loss_fn_inputs"]["checkpoint_version"] == [1]               # weight_version 0 -> policy v1
    frozen = json.loads(sr.LAB_CFG.fixed_file.read_text())
    assert set(frozen) == {sr._ACCUM_SEG_TRIAL[c[0][0]["id"]] for c in claims}
    wf.publish_model_binding(None, 9)                                         # policy v9 = weights after step 8
    assert wf.step == 8
    monkey_stale = sr.LAB_CFG.max_staleness
    sr.LAB_CFG.max_staleness = 6
    try:
        assert wf.claim_datum() is None                                       # v0 data at step 8: stale (8 > 6)
    finally:
        sr.LAB_CFG.max_staleness = monkey_stale


def test_platoon_datum_equals_dict_form():
    pytest.importorskip("platoon"); pytest.importorskip("tinker")
    from src.lab_credit.spool import segments
    from src.platoon_spool.workflow import datum_to_dict, segment_datum, segment_datum_dict
    for seg in segments(condensed("t")):
        a = datum_to_dict(segment_datum(seg, -0.25, 4))
        b = segment_datum_dict(seg, -0.25, 4)
        assert a["model_input"] == b["model_input"]
        for k, v in b["loss_fn_inputs"].items():
            assert a["loss_fn_inputs"][k] == pytest.approx(v, abs=0, rel=1e-6) if k in ("logprobs", "advantages") \
                else a["loss_fn_inputs"][k] == v
