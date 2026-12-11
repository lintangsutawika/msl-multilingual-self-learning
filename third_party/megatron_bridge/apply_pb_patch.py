"""Patch Megatron-Bridge shared-outer LoRA export: name each per-expert tensor experts.<i>.
when the HF base name is packed (Qwen3.5/3.6 MoE: experts.gate_up_proj, no expert index)."""
import sys
p = sys.argv[1]
s = open(p).read()
old = """                        if side_is_shared:
                            # The shared tensor is not "expert N"'s weight;"""
new = """                        if not side_is_shared:
                            # PATCH(tts-miles): packed HF experts (Qwen3.5/3.6: experts.gate_up_proj)
                            # carry no expert index, so all num_moe_experts per-expert tensors got the
                            # SAME name -- the last expert overwrote the rest on save, and SGLang took the
                            # name as a plain (non-MoE) weight. SGLang's shared-outer contract wants the
                            # per-expert side as experts.<i>.<module>, so insert the index.
                            base_hf_weight_names = [
                                n if re.search(r"\\bexperts\\.\\d+\\.", n)
                                else re.sub(r"\\bexperts\\.", f"experts.{expert_idx}.", n, count=1)
                                for n in base_hf_weight_names
                            ]
                        if side_is_shared:
                            # The shared tensor is not "expert N"'s weight;"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)
open(p, "w").write(s)
print("patched")
