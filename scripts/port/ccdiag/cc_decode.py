"""Decode raw spool calls (prompt tail + response, special tokens kept) to see what the model saw and emitted.

Usage: python cc_decode.py TOKENIZER_DIR OUT.txt SPOOL.jsonl [SPOOL.jsonl ...]
Per spool file: the first call (system prompt head), 3 calls that ended with finish_reason "stop" and no tool calls
(the model ending its turn), the calls right before and after each of those, and 2 tool_calls calls.
"""
import json, sys
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
out = open(sys.argv[2], "w")


def dec(ids):
    return tok.decode(ids, skip_special_tokens=False)


for sp in sys.argv[3:]:
    recs = []
    for l in open(sp, errors="ignore"):
        try:
            recs.append(json.loads(l))
        except Exception:
            pass
    out.write(f"\n\n######################## {sp}: {len(recs)} calls\n")
    if not recs:
        continue
    out.write("=== call 0 prompt head (system prompt + first user turn)\n" + dec(recs[0]["prompt_token_ids"])[:6000] + "\n")
    stops = [i for i, r in enumerate(recs) if r.get("finish_reason") == "stop" and not r.get("tool_calls")]
    tools = [i for i, r in enumerate(recs) if r.get("tool_calls")]
    out.write(f"stop-without-tools calls: {len(stops)} of {len(recs)}; first indices {stops[:20]}\n")
    picks = []
    for i in (stops[len(stops) // 4: len(stops) // 4 + 1] + stops[len(stops) // 2: len(stops) // 2 + 1] + stops[-1:]):
        picks += [i, i + 1]
    picks += tools[len(tools) // 3: len(tools) // 3 + 1] + tools[-1:]
    for i in sorted(set(p for p in picks if 0 <= p < len(recs))):
        r = recs[i]
        out.write(f"\n=== call {i} finish={r.get('finish_reason')} ntool={len(r.get('tool_calls') or [])} "
                  f"prompt_tokens={len(r['prompt_token_ids'])} completion_tokens={len(r['response_token_ids'])} "
                  f"n_messages={r.get('n_messages')} sampling={r.get('sampling')}\n")
        out.write("--- prompt tail\n" + dec(r["prompt_token_ids"][-1500:])[-5000:] + "\n")
        out.write("--- response (raw tokens)\n" + dec(r["response_token_ids"])[-4000:] + "\n")
        out.write("--- parsed tool_calls\n" + json.dumps(r.get("tool_calls"))[:1500] + "\n")
out.close()
