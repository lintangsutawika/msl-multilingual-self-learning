# Sourced by the lab-format eval launchers (scripts/port/eval_lite_lab.sh, scripts/port/eval_full.sh): which lab agent
# the eval runs (docs/port/README.md "Defaults and opt-outs"). Sets AGENT_KIND, EXT_TOKENS, CAPTURE; exits 2 on a bad value.
#   DISPATCH_AGENT_KIND  external (default: the external Harbor LabAgent from MSL_EXT_VENV, default ~/msl-ext-venv)
#                        | installed (the in-sandbox lab runner: the old default)
#   DISPATCH_EXT_TOKENS  external only: token ids / logprobs in the trajectories; default off for evals (nothing trains
#                        on them); on when asked for
#   CAPTURE              the forwarder's spool (the shadow spool): default 0 with the external agent, 1 with the
#                        installed one (unchanged old path)
# Single-agent (non-lab) OpenHands evals and the Claude Code evals do not source this: they are unchanged.
AGENT_KIND="${DISPATCH_AGENT_KIND:-external}"
case "$AGENT_KIND" in
  external)
    EXT_TOKENS="${DISPATCH_EXT_TOKENS:-off}"
    case "$EXT_TOKENS" in on|off) ;; *) echo "DISPATCH_EXT_TOKENS must be on or off (got $EXT_TOKENS)" >&2; exit 2 ;; esac
    CAPTURE="${CAPTURE:-0}"
    _ev="${MSL_EXT_VENV:-$HOME/msl-ext-venv}"
    [ -x "$_ev/bin/harbor" ] || { echo "DISPATCH_AGENT_KIND=external needs the external agent's venv: $_ev/bin/harbor missing (scripts/port/mk_ext_venv.sh), or set DISPATCH_AGENT_KIND=installed" >&2; exit 2; }
    ;;
  installed)
    [ -z "${DISPATCH_EXT_TOKENS:-}" ] || echo "note: DISPATCH_EXT_TOKENS is ignored with DISPATCH_AGENT_KIND=installed" >&2
    EXT_TOKENS=""
    CAPTURE="${CAPTURE:-1}"
    ;;
  *) echo "DISPATCH_AGENT_KIND must be external or installed (got $AGENT_KIND)" >&2; exit 2 ;;
esac
case "$CAPTURE" in 0|1) ;; *) echo "CAPTURE must be 0 or 1 (got $CAPTURE)" >&2; exit 2 ;; esac
lab_eval_agent_line() {
  if [ "$AGENT_KIND" = external ]; then
    echo "external LabAgent (DISPATCH_AGENT_KIND=external${DISPATCH_AGENT_KIND:+, set}), tokens $EXT_TOKENS, forwarder spool CAPTURE=$CAPTURE"
  else
    echo "installed lab runner (DISPATCH_AGENT_KIND=installed), forwarder spool CAPTURE=$CAPTURE"
  fi
}
lab_eval_agent_print() {
  echo "  DISPATCH_AGENT_KIND=$AGENT_KIND ($([ -n "${DISPATCH_AGENT_KIND:-}" ] && echo set || echo default))"
  echo "  DISPATCH_EXT_TOKENS=${EXT_TOKENS:-n/a}"
  echo "  CAPTURE=$CAPTURE"
}
