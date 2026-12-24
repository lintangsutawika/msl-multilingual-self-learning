"""Human summary of SGLangPool.health() (from harnessforge.pool.__main__._summary)."""
from __future__ import annotations


def _summary(h: dict) -> str:
    lines = [f"pool {h['pool_id']}  status={h['status']}  policy={h['policy']['id']} "
             f"({h['policy']['path']})"
             + (f"  lent={ {k: v.get('to') for k, v in h['lent'].items()} }" if h.get("lent") else ""),
             f"endpoint {h.get('endpoint', '-')}  engines ok {h['engines_ok']}/"
             f"{h['engines_total']}"]
    if h.get("router"):
        r = h["router"]
        lines.append(f"router {r['url']} ok={r['ok']} workers={len(r['workers'])}")
    for n in h["nodes"]:
        lines.append(f"  node {n['index']} job {n['job_id']} [{n['job']['state']}] "
                     f"host={n['host']} status={n['status']}"
                     + (f" LENT to {n['lent_to']}" if n.get("lent_to") else ""))
        for e in n["engines"]:
            lines.append(f"    {e['url']} ok={e['ok']} version={e.get('weight_version')} "
                         f"running={e.get('running')} queued={e.get('queued')}"
                         + (f" HELD ({e['held']})" if e.get("held") else ""))
    return "\n".join(lines)
