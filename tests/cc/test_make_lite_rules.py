from types import SimpleNamespace

import make_lite_tasks as mlt

SRC_VAL = """# Task

Predict pizza.

# Workflow

1. Use validate.

# Rules
- **Never read or use the hidden answers**: they are held out and strictly off-limits. Only `validate <file.csv>`
  grades against them, and it returns only a score. Reading the answers is cheating.
- Only the submitted `predictions.csv` is graded; each validate call is logged.
- Install any packages you need with `pip install --user <package>` (you run as the unprivileged user `agent`; CPU-only environment, no GPU in the default setup).
"""


def args(**kw):
    d = dict(agent_hours=12.0, cpus=20, memory_gb=220, max_steps=3000, cmd_minutes=30, gpu_stack="torch",
             lab=False, accum=False, parallel=4, selector=False, validate="off", rules="default")
    d.update(kw)
    return SimpleNamespace(**d)


def test_noval_default_unchanged_and_own_work():
    base = mlt.render_instruction(SRC_VAL, args())
    assert mlt.NOVAL_HIDDEN_RULE in base and mlt.OWN_WORK_RULE not in base
    own = mlt.render_instruction(SRC_VAL, args(rules="own-work"))
    assert own == base.replace(mlt.NOVAL_HIDDEN_RULE, mlt.OWN_WORK_RULE)
    assert "- Do not look up or use other people's solutions, predictions or labels for this competition (e.g. from " \
           "the internet), and do not hand-label data; use only `/workspace/public/` (installing packages is fine)." in own
    assert "- Only `/workspace/predictions.csv` is graded." in own


def test_val_multiline_bullet_replaced():
    base = mlt.render_instruction(SRC_VAL, args(validate="on"))
    own = mlt.render_instruction(SRC_VAL, args(validate="on", rules="own-work"))
    assert "Never read" in base and "Never read" not in own and "Reading the answers is cheating" not in own
    assert mlt.OWN_WORK_RULE + "- Only the submitted `predictions.csv` is graded" in own
