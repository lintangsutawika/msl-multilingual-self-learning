"""Prefix-break statistics of a run's text-mode trajectories (what TITO fixes; src/agents/tito.py).

    python tests/extagent/prefix_breaks.py RUN_DIR --tokenizer <HF dir> [--out breaks.json]

For every conversation trajectory (agent steps in call order), each pair of consecutive calls either extends (next
prompt = prompt + sampled completion + new tokens: one training segment) or breaks. A break is classified:
  condenser            either call is a condenser summary call (usage_id condenser), or the history shrank
  new_user_message     a user message (nudge) came between: Qwen3.5 re-renders earlier turns (drops past thinking)
  history_rerendered   the next prompt does not even start with the previous prompt (earlier turns rendered anew)
  reasoning_dropped    the next prompt has the previous turn re-rendered without the sampled reasoning (OpenHands
                       does not echo reasoning_content; the template renders an empty think block), rest equal
  whitespace           the re-rendered turn equals the sampled one up to whitespace
  tool_call_reserialised  the re-rendered tool call(s) differ from the sampled text (parameter order / formatting)
  cut                  the completion has no stop token (finish_reason length) and the template closed the turn
  other
The first three survive TITO (new streams); the rest are what TITO stitches over.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--out", default="")
a = ap.parse_args()
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.tokenizer)
STOPS = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def diff_snippet(x: str, y: str, w: int = 70) -> dict:
    i = next((k for k in range(min(len(x), len(y))) if x[k] != y[k]), min(len(x), len(y)))
    return {"sampled": x[max(0, i - 20): i + w], "rerendered": y[max(0, i - 20): i + w]}


def classify(prev, cur, user_between):
    """(class, example) with the classes of the coordinator's breakdown:
    a_last_query_moved   a real user message (not a tool response) came between: the template renders earlier turns
                         without their <think> (Qwen: reasoning kept only after the last real user query)
    b_tool_call_reserialised  the re-rendered <tool_call> text differs from the sampled one
    c_whitespace_trim    the re-rendered turn equals the sampled one up to whitespace (trim / re-wrap); also
                         c_same_text_retokenized (same text, other ids) and c_boundary_retokenized (the generation
                         prompt's last token merges with the re-rendered turn)
    d_reasoning_not_echoed  the previous turn came back with an empty think block, no user message between
                         (OpenHands did not pass reasoning_content back)
    e_condenser          a condenser call, or the history shrank
    f_other"""
    if prev["usage_id"] == "condenser" or cur["usage_id"] == "condenser":
        return "e_condenser", None
    P, R, Q = prev["p"], prev["r"], cur["p"]
    if len(Q) < len(P):
        return "e_condenser", None
    if Q[: len(P)] != P:
        if Q[: len(P) - 1] == P[:-1]:  # only the generation prompt's last token ("<think>\n") merged with the turn
            return "c_boundary_retokenized", {"prompt_last": P[-1:], "rerendered": Q[len(P) - 1: len(P) + 1]}
        return ("a_last_query_moved" if user_between else "f_other:history_rerendered"), None
    raw = tok.decode(R)
    rest = tok.decode(Q[len(P):])
    end = "<|im_end|>"
    rer = rest[: rest.find(end) + len(end)] if end in rest else rest
    if not R or R[-1] not in STOPS:
        return "f_other:cut", diff_snippet(raw, rer)
    split = lambda t: (t.split("</think>", 1)[0], t.split("</think>", 1)[1]) if "</think>" in t else ("", t)
    (rr, ra), (er, ea) = split(raw), split(rer)
    if norm(rr) and not norm(er):
        return ("a_last_query_moved" if user_between else "d_reasoning_not_echoed"), diff_snippet(raw, rer)
    if raw == rer:  # the same text, other token ids: BPE in context (the re-render tokenizes the whole prompt)
        return "c_same_text_retokenized", {"sampled_ids_tail": R[-6:], "rerendered_ids_tail": Q[len(P):][:len(R)][-6:]}
    if norm(raw) == norm(rer):
        return "c_whitespace_trim", diff_snippet(raw, rer)
    if "<tool_call>" in ra or "<tool_call>" in ea:
        if norm(rr) == norm(er):
            return "b_tool_call_reserialised", diff_snippet(ra, ea)
    return "f_other", diff_snippet(raw, rer)


out = {"run": a.run, "conversations": {}, "total": Counter()}
examples: dict = {}
user_turns: list = []
for f in sorted(Path(a.run).glob("trials/*/*/agent/trajectories/*.json")):
    t = json.loads(f.read_text())
    calls, user_seen, items, user_text = [], False, [], ""
    for st in t.get("steps") or []:
        if st.get("source") == "user" and calls:
            user_seen = True
            user_text = str(st.get("message"))
        if st.get("source") != "agent" or st.get("llm_call_count") != 1:
            continue
        m = st.get("metrics") or {}
        ex = m.get("extra") or {}
        if m.get("prompt_token_ids") is None:
            continue
        calls.append({"p": m["prompt_token_ids"], "r": m.get("completion_token_ids") or [],
                      "usage_id": ex.get("usage_id"), "ts": ex.get("ts"), "user_before": user_seen,
                      "finish": ex.get("finish_reason"), "user_text": user_text})
        user_seen, user_text = False, ""
    c = Counter()
    stop_end = sum(1 for x in calls if x["r"] and x["r"][-1] in STOPS)
    for prev, cur in zip(calls, calls[1:]):
        ext = cur["p"][: len(prev["p"]) + len(prev["r"])] == prev["p"] + prev["r"]
        if ext:
            k, ex = "extends", None
        else:
            k, ex = classify(prev, cur, cur["user_before"])
            if ex is not None and len(examples.setdefault(k, [])) < 4:
                examples[k].append(ex)
            if cur["user_before"]:
                user_turns.append(cur["user_text"][:120])
        c[k] += 1
        items.append(k)
    out["conversations"][str(f.relative_to(a.run))] = {"calls": len(calls), "pairs": dict(c),
                                                        "completions_ending_in_stop_token": stop_end,
                                                        "sequence": items}
    out["total"].update(c)
tot = out["total"]
pairs = sum(tot.values())
out["total"] = dict(tot)
out["summary"] = {"pairs": pairs, "extends": tot.get("extends", 0),
                  "breaks": pairs - tot.get("extends", 0),
                  "tito_fixable": sum(v for k, v in tot.items() if k[:2] in ("b_", "c_", "d_") or k == "f_other:cut"),
                  "tito_remaining": sum(v for k, v in tot.items() if k != "extends" and (k[:2] in ("a_", "e_")
                                                                                       or k == "f_other:history_rerendered")),
                  "user_turns_between_calls": user_turns[:20]}
out["examples"] = examples
print(json.dumps({"total": out["total"], "summary": out["summary"], "examples": examples,
                  "per_conversation": {k: {x: v[x] for x in ("calls", "pairs", "completions_ending_in_stop_token")}
                                       for k, v in out["conversations"].items()}}, indent=1))
if a.out:
    Path(a.out).write_text(json.dumps(out, indent=1))
