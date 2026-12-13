"""Make src/trainer/miles_patches/model.py from the SIF's /root/miles/miles/backends/megatron_utils/model.py.

MSL patch (bridge mode + bshd + context parallelism, needed for Qwen3.6-35B-A3B LoRA at 100k+ tokens): MILES slices
each bshd sequence into its zigzag CP chunks BEFORE the model call, but Megatron-Bridge's Qwen3.5/3.6 (Qwen3VL)
model expects the FULL sequence in bshd and does the zigzag split itself (tokens, MRoPE positions, loss mask), then
returns (output, sliced_loss_mask). Unpatched, every CP>1 forward split the already-local chunk again and crashed on
the tuple. Patched: in bridge mode with CP>1 and bshd the model gets the full padded tokens + loss mask (the bridge's
split_data_cp_rank is the same zigzag layout as MILES' slice_with_cp, padding to 2*cp*ceil(max_len/(2*cp))), and the
tuple is unwrapped, so the output is exactly the local zigzag chunk MILES' loss code expects.
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()

helper = '''

# --- MSL patch: Megatron-Bridge VL models (Qwen3.5/3.6) + bshd + CP: full-sequence inputs, unwrap (output, loss_mask)
def _msl_bridge_cp_inputs(args, batch):
    import torch.nn.functional as _F
    from miles.backends.training_utils.parallel import get_parallel_state as _gps
    cp = _gps().cp.size
    if cp <= 1 or args.qkv_format != "bshd" or getattr(args, "megatron_to_hf_mode", None) != "bridge":
        return batch["tokens"], batch["full_loss_masks"]
    max_len = batch["max_seq_lens"][0]
    full = 2 * cp * ((max_len + 2 * cp - 1) // (2 * cp))
    toks = torch.stack([_F.pad(t, (0, full - t.size(0)), value=0) for t in batch["unconcat_tokens"]])
    masks = []
    for lm, tl, rl in zip(batch["loss_masks"], batch["total_lengths"], batch["response_lengths"], strict=True):
        m = _F.pad(lm, (tl - rl - 1, 1), value=0)
        masks.append(_F.pad(m, (0, full - m.size(0)), value=0))
    return toks, torch.stack(masks).to(batch["full_loss_masks"].dtype)


def _msl_unwrap(out):
    return out[0] if isinstance(out, tuple) else out
'''

# 1) helper after imports: insert before the first top-level "def "
i = s.index("\ndef ")
s = s[:i] + helper + s[i:]

# 2) forward_only call
old = '''        output_tensor = model(
            input_ids=tokens,
            position_ids=None,
            attention_mask=None,
            labels=None,
            packed_seq_params=packed_seq_params,
            loss_mask=batch["full_loss_masks"],'''
new = '''        _msl_tokens, _msl_loss_mask = _msl_bridge_cp_inputs(args, batch)
        output_tensor = model(
            input_ids=_msl_tokens,
            position_ids=None,
            attention_mask=None,
            labels=None,
            packed_seq_params=packed_seq_params,
            loss_mask=_msl_loss_mask,'''
assert s.count(old) == 1, "forward_only call"
s = s.replace(old, new)
old = '''            fp32_output=fp32_output,
        )

        return output_tensor, partial('''
new = '''            fp32_output=fp32_output,
        )
        output_tensor = _msl_unwrap(output_tensor)

        return output_tensor, partial('''
assert s.count(old) == 1, "forward_only return"
s = s.replace(old, new)

# 3) train forward_step
old = '''            forward_kwargs = {
                "input_ids": batch["tokens"],
                "position_ids": None,
                "attention_mask": None,
                "labels": None,
                "packed_seq_params": get_packed_seq_params(batch, args),
                "loss_mask": batch["full_loss_masks"],'''
new = '''            _msl_tokens, _msl_loss_mask = _msl_bridge_cp_inputs(args, batch)
            forward_kwargs = {
                "input_ids": _msl_tokens,
                "position_ids": None,
                "attention_mask": None,
                "labels": None,
                "packed_seq_params": get_packed_seq_params(batch, args),
                "loss_mask": _msl_loss_mask,'''
assert s.count(old) == 1, "train forward kwargs"
s = s.replace(old, new)
old = '''            output_tensor = model(**forward_kwargs, fp32_output=args.loss_type not in ("policy_loss", "sft_loss"))'''
new = '''            output_tensor = _msl_unwrap(model(**forward_kwargs, fp32_output=args.loss_type not in ("policy_loss", "sft_loss")))'''
assert s.count(old) == 1, "train forward call"
s = s.replace(old, new)
open(dst, "w").write(s)
print("patched", dst)
