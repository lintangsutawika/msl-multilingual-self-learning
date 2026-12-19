"""ContextDistill (src/lab_credit/opcd.py) offline: splicing, alignment against a scripted teacher, advantages, guards,
lessons, ScoringFailed handling, the SGLang transport against a local fake server, and (when a Qwen tokenizer is
cached) byte-exact splicing on a real chat template.  Runs on a bare python or in the platoon venv."""
import asyncio
import json
import sys
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.lab_credit import opcd as C  # noqa: E402

IM_START, IM_END, SEP, SYS, USER = 98, 99, 7, 50, 51


class Tok:
    """Word-level stand-in: each whitespace word is its int; "\\n\\n" is SEP, "system" SYS, "user\\n" USER."""

    def encode(self, text, add_special_tokens=False):
        if text == "system":
            return [SYS]
        if text == "user\n":
            return [USER]
        pre = [SEP] if text.startswith("\n\n") else []
        post = [SEP] if text.endswith("\n\n") and not text.startswith("\n\n") else []
        return pre + [int(w) for w in text.split()] + post

    def convert_tokens_to_ids(self, t):
        return {"<|im_end|>": IM_END, "<|im_start|>": IM_START}.get(t, -1)

    def get_vocab(self):
        return {"x": 1}


class Ints:
    def __init__(self, ids):
        self.ids = list(ids)

    def to_ints(self):
        return list(self.ids)


@dataclass
class Datum:
    model_input: Ints
    loss_fn_inputs: dict


@dataclass
class Sample:
    datum: Datum
    member: int

    @property
    def mask(self):
        return self.datum.loss_fn_inputs["mask"]

    @property
    def advantages(self):
        return self.datum.loss_fn_inputs["advantages"]

    def set_advantages(self, values):
        assert len(values) == len(self.mask)
        self.datum.loss_fn_inputs["advantages"] = [v if m > 0 else a for v, m, a in zip(values, self.mask, self.advantages)]


@dataclass
class Member:
    index: int
    task_reward: float
    task_reward_valid: bool = True


class Stats:
    def __init__(self):
        self.d = {}

    def scalar(self, **kw):
        self.d.update(kw)


@dataclass
class Group:
    rows: list
    members: list
    task_id: str = "t1"
    stats: Stats = field(default_factory=Stats)
    settings: object = None

    def samples(self):
        return self.rows


SYSTEM = [IM_START, SYS, 11, 12, IM_END]


def row(turns, member=0, reward=1.0, slp=-0.5, prefix=SYSTEM):
    """A merged multi-call row: ``turns`` = [(observation ids, action ids)]; targets = seq[1:], actions = the action
    tokens; the sampled logprob of every action token is ``slp``; the converter's reward on actions."""
    seq = list(prefix)
    acts = []
    for obs, act in turns:
        seq += obs
        acts += [0] * len(obs)
        seq += act
        acts += [1] * len(act)
    acts = ([0] * len(prefix) + acts)[1:]
    targets = seq[1:]
    lfi = {"target_tokens": targets, "logprobs": [slp if a else 0.0 for a in acts], "mask": [float(a) for a in acts],
           "advantages": [reward if a else 0.0 for a in acts]}
    return Sample(Datum(Ints(seq[:-1]), lfi), member)


def write_lessons(d: Path, tasks=None, domains=None, manifest=True):
    ids = {}
    for kind, items in (("tasks", tasks or {}), ("domains", domains or {})):
        (d / kind).mkdir(parents=True, exist_ok=True)
        for name, text in items.items():
            lid = C.lessons_hash(text.strip())
            (d / kind / f"{name}.json").write_text(json.dumps({"id": lid, "scope": kind[:-1], "text": text}))
            ids[f"{kind}/{name}.json"] = lid
    if manifest:
        (d / "manifest.json").write_text(json.dumps({"ids": ids}))
    return ids


def setup():
    return SimpleNamespace(name="opcd", entry="tbs", policy_views={})


def next_token_teacher(ctx_bonus=0.0, n_ctx=None):
    """Teacher whose score at position j is -seq[j+1]/1000 (+ ctx_bonus once c has been seen): exact alignment."""
    async def score(seqs):
        return [([-(t / 1000.0) + ctx_bonus for t in s[1:]], None) for s in seqs]
    return score


def est(tmp_path, scorer=None, tasks={"t1": "201 202 203"}, **kw):
    write_lessons(tmp_path, tasks=tasks)
    o = {"teacher": "sglang", "teacher_url": "http://x", "lessons_dir": str(tmp_path), "require_grad_clip": False, **kw}
    return C.ContextDistill(setup(), o, tokenizer=Tok(), scorer=scorer or next_token_teacher())


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------------------------------------- splicing

def test_splice_unsplice_roundtrip_and_insert_points():
    prompt = [IM_START, SYS, 11, 12, IM_END, IM_START, USER, 30, 31, IM_END]
    at = C.insert_point(prompt, IM_END, system_head=[IM_START, SYS])
    assert at == 4
    sp = C.splice(prompt, at, [SEP, 201, 202])
    assert sp == [IM_START, SYS, 11, 12, SEP, 201, 202, IM_END, IM_START, USER, 30, 31, IM_END]
    assert C.unsplice_ids(sp, at, 3) == prompt
    at_u = C.insert_point(prompt, IM_END, insert="user_start", user_head=[IM_START, USER])
    assert at_u == 7 and C.splice(prompt, at_u, [201, SEP])[7:9] == [201, SEP]
    with pytest.raises(ValueError):  # no system message first
        C.insert_point([IM_START, USER, 1, IM_END], IM_END, system_head=[IM_START, SYS])
    with pytest.raises(ValueError):
        C.insert_point([1, 2, 3], IM_END)


def test_unsplice_drops_exactly_the_context_predictions():
    prompt = [1, 2, 3, IM_END, 5, 6]
    last = 7
    targets = prompt[1:] + [last]
    ctx = [100, 101, 102]
    at = C.insert_point(prompt, IM_END)
    seq = C.splice(prompt, at, ctx) + [last]
    scores = [-t / 1000 for t in seq[1:]]  # the logprob "of" each next token
    back = C.unsplice(scores, at, len(ctx), len(targets))
    assert back == [-t / 1000 for t in targets]
    with pytest.raises(C.ScoringFailed):
        C.unsplice(scores[:-1], at, len(ctx), len(targets))


def test_alignment_multiturn_row(tmp_path):
    e = est(tmp_path, kl_coef=1.0)
    r = row([([IM_START, USER, 30, IM_END], [40, 41, 42]), ([IM_START, 52, 60, IM_END], [43, 44])], slp=-0.5)
    g = Group([r], [Member(0, 1.0)])
    run(e.assign(g))
    lfi = r.datum.loss_fn_inputs
    for t, m, a in zip(lfi["target_tokens"], lfi["mask"], lfi["advantages"]):
        if m > 0:  # -(s - t) with t = -token/1000, s = -0.5
            assert a == pytest.approx(-(-0.5 - (-t / 1000)))
        else:
            assert a == 0.0
    assert r.opcd_lessons_id == C.lessons_hash("201 202 203")
    assert g.stats.d["credit/opcd/context_tokens"] == 4.0  # SEP + 3
    assert g.stats.d["credit/opcd/action_tokens"] == 5.0


def test_teacher_sees_context_spliced_in_system(tmp_path):
    seen = []

    async def scorer(seqs):
        seen.extend(seqs)
        return [([0.0] * (len(s) - 1), None) for s in seqs]

    e = est(tmp_path, scorer=scorer)
    r = row([([IM_START, USER, 30, IM_END], [40, 41])])
    run(e.assign(Group([r], [Member(0, 1.0)])))
    full = r.datum.model_input.to_ints() + [r.datum.loss_fn_inputs["target_tokens"][-1]]
    assert seen[0] == [IM_START, SYS, 11, 12, SEP, 201, 202, 203, IM_END] + full[5:]


# ------------------------------------------------------------------------------------------------ advantages

def test_adv_clip_and_kl_coef(tmp_path):
    e = est(tmp_path, scorer=next_token_teacher(ctx_bonus=5.0), kl_coef=2.0, adv_clip=1.0)
    r = row([([IM_START, USER, 30, IM_END], [40])])
    run(e.assign(Group([r], [Member(0, 1.0)])))
    acts = [a for a, m in zip(r.advantages, r.mask) if m > 0]
    assert acts == [1.0]


def test_reward_term_uses_group_baseline(tmp_path):
    teacher = next_token_teacher()
    e = est(tmp_path, scorer=teacher, kl_coef=0.0, reward_coef=1.0)
    r0 = row([([IM_START, USER, 30, IM_END], [40])], member=0, reward=1.0)
    r1 = row([([IM_START, USER, 30, IM_END], [40])], member=1, reward=0.0)
    run(e.assign(Group([r0, r1], [Member(0, 1.0), Member(1, 0.0)])))
    assert [a for a, m in zip(r0.advantages, r0.mask) if m > 0] == [0.5]
    assert [a for a, m in zip(r1.advantages, r1.mask) if m > 0] == [-0.5]


def test_no_lessons_zeroes_and_counts(tmp_path):
    e = est(tmp_path)
    r = row([([IM_START, USER, 30, IM_END], [40])], reward=1.0)
    g = Group([r], [Member(0, 1.0)], task_id="other")
    run(e.assign(g))
    assert all(a == 0.0 for a in r.advantages)
    assert g.stats.d["credit/opcd/no_context"] == 1.0


def test_unspliceable_row_zeroed(tmp_path):
    e = est(tmp_path)
    bad = row([([30, IM_END], [40])], prefix=[IM_START, USER, 9])  # no system message first
    good = row([([IM_START, USER, 30, IM_END], [40])])
    g = Group([bad, good], [Member(0, 1.0)])
    run(e.assign(g))
    assert all(a == 0.0 for a in bad.advantages)
    assert g.stats.d["credit/opcd/unspliceable_rows"] == 1.0
    assert any(a != 0.0 for a in good.advantages)


# ------------------------------------------------------------------------------------------------ failures

def _untouched(r):
    return [a for a, m in zip(r.advantages, r.mask) if m > 0] == [1.0] * int(sum(r.mask))


def test_teacher_exception_is_scoring_failed(tmp_path):
    async def boom(seqs):
        raise ConnectionError("refused")

    e = est(tmp_path, scorer=boom)
    r = row([([IM_START, USER, 30, IM_END], [40])])
    with pytest.raises(C.ScoringFailed):
        run(e.assign(Group([r], [Member(0, 1.0)])))
    assert _untouched(r)


def test_misaligned_teacher_is_scoring_failed(tmp_path):
    async def short(seqs):
        return [([0.0] * (len(s) - 2), None) for s in seqs]

    e = est(tmp_path, scorer=short)
    r = row([([IM_START, USER, 30, IM_END], [40])])
    with pytest.raises(C.ScoringFailed):
        run(e.assign(Group([r], [Member(0, 1.0)])))
    assert _untouched(r)

    async def fewer_rows(seqs):
        return []

    e2 = est(tmp_path, scorer=fewer_rows)
    with pytest.raises(C.ScoringFailed):
        run(e2.assign(Group([row([([IM_START, USER, 30, IM_END], [40])])], [Member(0, 1.0)])))


def test_teacher_context_len(tmp_path):
    e = est(tmp_path, teacher_context_len=8)
    with pytest.raises(C.ScoringFailed):
        run(e.assign(Group([row([([IM_START, USER, 30, IM_END], [40])])], [Member(0, 1.0)])))


# ------------------------------------------------------------------------------------------------ guards

def test_guard_actions(tmp_path):
    # teacher much higher than the student -> large forward KL estimate
    hot = next_token_teacher(ctx_bonus=3.0)
    r = row([([IM_START, USER, 30, IM_END], [40, 41])], slp=-3.0)
    e = est(tmp_path, scorer=hot, max_fwd_kl=1.0, guard_action="stop")
    with pytest.raises(C.GuardTripped):
        run(e.assign(Group([r], [Member(0, 1.0)])))
    assert _untouched(r)
    e = est(tmp_path, scorer=hot, max_fwd_kl=1.0, guard_action="fail_group")
    with pytest.raises(C.ScoringFailed):
        run(e.assign(Group([r], [Member(0, 1.0)])))
    e = est(tmp_path, scorer=hot, max_fwd_kl=1.0, guard_action="log")
    g = Group([r], [Member(0, 1.0)])
    run(e.assign(g))
    assert g.stats.d["credit/opcd/guard_trips"] == 1.0 and e.trips


def test_student_logprob_floor_and_min_tokens(tmp_path):
    e = est(tmp_path, min_student_logprob=-1.0)
    with pytest.raises(C.GuardTripped):
        run(e.assign(Group([row([([IM_START, USER, 30, IM_END], [40])], slp=-2.0)], [Member(0, 1.0)])))
    e = est(tmp_path, min_action_tokens=5)
    r = row([([IM_START, USER, 30, IM_END], [40])])
    g = Group([r], [Member(0, 1.0)])
    run(e.assign(g))
    assert all(a == 0.0 for a in r.advantages) and g.stats.d["credit/opcd/below_min_tokens"] == 1.0


def test_trailing_guard_reads_settled_history_only(tmp_path):
    e = est(tmp_path, guard_window=3, fwd_kl_factor=2.0, student_logprob_drop=None)
    calm = next_token_teacher(ctx_bonus=0.0)
    for _ in range(3):  # three settled groups with a small forward KL
        g = Group([row([([IM_START, USER, 30, IM_END], [40])], slp=-0.05)], [Member(0, 1.0)])
        run(e.assign(g))
        e.settle(g)
    assert len(e.state()["hist"]) == 3
    e._scorer = next_token_teacher(ctx_bonus=2.0)
    g = Group([row([([IM_START, USER, 30, IM_END], [40])], slp=-0.05)], [Member(0, 1.0)])
    with pytest.raises(C.GuardTripped):
        run(e.assign(g))
    # state survives a checkpoint
    e2 = est(tmp_path, guard_window=3)
    e2.load_state(e.state())
    assert e2.state() == e.state()


def test_topk_cover_guard(tmp_path):
    async def tops(seqs):  # the teacher's top-k never holds the next token
        return [([-1.0] * (len(s) - 1), [{0}] * (len(s) - 1)) for s in seqs]

    e = est(tmp_path, scorer=tops, teacher_topk=4, min_topk_cover=0.5, fwd_kl_factor=None)
    with pytest.raises(C.GuardTripped):
        run(e.assign(Group([row([([IM_START, USER, 30, IM_END], [40])])], [Member(0, 1.0)])))


def test_check_min_batch_and_grad_clip(tmp_path):
    write_lessons(tmp_path, tasks={"t1": "1"})
    o = C.ContextDistillOptions(teacher="sglang", teacher_url="http://x", lessons_dir=str(tmp_path), min_batch_groups=32)
    cfg = SimpleNamespace(policies={}, train=SimpleNamespace(model_name="m", batch_size=16,
                                                             optimizer=SimpleNamespace(grad_clip_norm=None)))
    with pytest.raises(ValueError, match="min_batch_groups"):
        C.ContextDistill.check(o, SimpleNamespace(config=cfg))
    cfg.train.batch_size = 64
    with pytest.raises(ValueError, match="grad_clip_norm"):
        C.ContextDistill.check(o, SimpleNamespace(config=cfg))
    cfg.train.optimizer.grad_clip_norm = 1.0
    C.ContextDistill.check(o, SimpleNamespace(config=cfg))
    po = C.ContextDistillOptions(teacher="policy:base", lessons_dir=str(tmp_path))
    cfg.policies = {"base": SimpleNamespace(trainable=True, model_name="m")}
    with pytest.raises(ValueError, match="frozen"):
        C.ContextDistill.check(po, SimpleNamespace(config=cfg))
    cfg.policies["base"].trainable = False
    C.ContextDistill.check(po, SimpleNamespace(config=cfg))


def test_options_validation():
    with pytest.raises(ValueError):
        C.ContextDistillOptions(teacher="sglang", lessons_dir="x")  # no url
    with pytest.raises(ValueError):
        C.ContextDistillOptions(teacher="tinker", teacher_url="u", lessons_dir="x")
    with pytest.raises(ValueError):
        C.ContextDistillOptions(teacher="sglang", teacher_url="u", lessons_dir="x", min_topk_cover=0.9)
    with pytest.raises(ValueError):
        C.ContextDistillOptions(teacher="sglang", teacher_url="u", lessons_dir="x", lessons_url="y")


# ------------------------------------------------------------------------------------------------ lessons

def test_lessons_manifest_and_hash_refusals(tmp_path):
    write_lessons(tmp_path, tasks={"t1": "201 202"})
    f = tmp_path / "tasks" / "t1.json"
    d = json.loads(f.read_text())
    d["text"] = "201 203"  # edited, id stale
    f.write_text(json.dumps(d))
    e = C.ContextDistill(setup(), {"teacher": "sglang", "teacher_url": "u", "lessons_dir": str(tmp_path)},
                         tokenizer=Tok(), scorer=next_token_teacher())
    with pytest.raises(ValueError, match="hash"):
        e.store.get("t1")
    d["id"] = C.lessons_hash("201 203")  # rehashed, but the manifest still pins the old id
    f.write_text(json.dumps(d))
    e = C.ContextDistill(setup(), {"teacher": "sglang", "teacher_url": "u", "lessons_dir": str(tmp_path)},
                         tokenizer=Tok(), scorer=next_token_teacher())
    with pytest.raises(ValueError, match="manifest"):
        e.store.get("t1")


def test_domain_scope_and_credit_log(tmp_path):
    lessons = tmp_path / "L"
    lessons.mkdir()
    write_lessons(lessons, tasks={"t1": "201"}, domains={"chem": "301 302"})
    idx = tmp_path / "idx.jsonl"
    idx.write_text(json.dumps({"task_id": "t2", "domain": "chem"}) + "\n")
    log = tmp_path / "credit.jsonl"
    e = C.ContextDistill(setup(), {"teacher": "sglang", "teacher_url": "u", "lessons_dir": str(lessons),
                                   "lessons_scope": "task_or_domain", "domain_index": str(idx), "credit_log": str(log)},
                         tokenizer=Tok(), scorer=next_token_teacher())
    g = Group([row([([IM_START, USER, 30, IM_END], [40])]), row([([IM_START, USER, 31, IM_END], [41])], member=1)],
              [Member(0, 1.0), Member(1, 0.0)], task_id="t2")
    run(e.assign(g))
    e.settle(g)
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(lines) == 2 and {x["lessons_id"] for x in lines} == {C.lessons_hash("301 302")}
    assert {x["scope"] for x in lines} == {"domain"} and lines[0]["task"] == "t2"


# ------------------------------------------------------------------------------------------------ sglang transport

class FakeSGLang(BaseHTTPRequestHandler):
    mode = "ok"

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ids = body["input_ids"]
        assert body["sampling_params"]["max_new_tokens"] == 0 and body["return_logprob"]
        lps = [[None, ids[0], None]] + [[-(t / 1000.0), t, None] for t in ids[1:]]
        if FakeSGLang.mode == "wrong_id":
            lps[2][1] = 12345
        if FakeSGLang.mode == "500":
            self.send_response(500)
            self.end_headers()
            return
        meta = {"input_token_logprobs": lps}
        if body.get("top_logprobs_num"):
            meta["input_top_logprobs"] = [None] + [[[-0.1, t, None]] for t in ids[1:]]
        out = json.dumps({"text": "", "meta_info": meta}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def sglang_url():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeSGLang)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    FakeSGLang.mode = "ok"


def test_sglang_transport(tmp_path, sglang_url):
    write_lessons(tmp_path, tasks={"t1": "201 202"})
    o = {"teacher": "sglang", "teacher_url": sglang_url, "lessons_dir": str(tmp_path), "teacher_topk": 3,
         "min_topk_cover": 0.99, "timeout_s": 10}
    e = C.ContextDistill(setup(), o, tokenizer=Tok())
    r = row([([IM_START, USER, 30, IM_END], [40, 41])], slp=-0.5)
    g = Group([r], [Member(0, 1.0)])
    run(e.assign(g))
    for t, m, a in zip(r.datum.loss_fn_inputs["target_tokens"], r.mask, r.advantages):
        if m > 0:
            assert a == pytest.approx(-(-0.5 + t / 1000))
    assert g.stats.d["credit/opcd/teacher_topk_cover"] == 1.0
    for mode in ("wrong_id", "500"):
        FakeSGLang.mode = mode
        with pytest.raises(C.ScoringFailed):
            run(e.assign(Group([row([([IM_START, USER, 30, IM_END], [40])])], [Member(0, 1.0)])))


# ------------------------------------------------------------------------------------------------ real tokenizer

def _qwen_tokenizer():
    try:
        from transformers import AutoTokenizer
    except Exception:
        return None
    import os
    for name in (os.environ.get("OPCD_TEST_TOKENIZER"), "Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.6-27B", "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-4B"):
        if not name:
            continue
        try:
            return AutoTokenizer.from_pretrained(name, local_files_only=True)
        except Exception:
            continue
    return None


def test_real_template_byte_exact(tmp_path):
    tok = _qwen_tokenizer()
    if tok is None:
        pytest.skip("no Qwen tokenizer cached")
    msgs = [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "Fit the model."},
            {"role": "assistant", "content": "I will run ls."}, {"role": "user", "content": "ok"}]
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
    ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
    text = "Lessons: cross-validate before submitting."
    write_lessons(tmp_path, tasks={"t1": text})
    e = C.ContextDistill(setup(), {"teacher": "sglang", "teacher_url": "u", "lessons_dir": str(tmp_path)},
                         tokenizer=tok, scorer=next_token_teacher())
    at = C.insert_point(ids, e.im_end_id, system_head=e.system_head)
    ctx = e.context_ids(e.store.get("t1"))
    sp = C.splice(ids, at, ctx)
    assert C.unsplice_ids(sp, at, len(ctx)) == ids  # byte-exact inverse
    dec = tok.decode(sp)
    assert dec.startswith("<|im_start|>system\nYou are an agent.\n\n" + text + "<|im_end|>")
    assert tok.decode(ids) == tok.decode(C.unsplice_ids(sp, at, len(ctx)))
    # the student's text after the system message is untouched, token for token
    assert sp[at + len(ctx):] == ids[at:]
