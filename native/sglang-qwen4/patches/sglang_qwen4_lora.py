"""SGLang's Qwen4 class: the LoRA dimensions Qwen 3.5's classes already have.

Qwen4ExpForConditionalGeneration (models/qwen4_exp.py) runs Qwen4ExpModel, a
subclass of Qwen3_5ForCausalLM, but does not pass on that class's
get_hidden_dim / supported_lora_modules, as Qwen 3.5's own multimodal class
does. Without them SGLang's LoRA pool falls back to a config-driven default
that knows neither the attention output gate (q_proj is twice the heads) nor
the GDN projection (in_proj_qkvz), and an adapter on them fails the boot
("get_hidden_dim not implemented for in_proj_qkv"). The patch adds the two,
delegating to the text model as Qwen3_5ForConditionalGeneration does.

Applied inside the container at each start (the container is --rm); a second
run changes nothing. Written against lmsysorg/sglang:qwen4 a574b8c4d271
(SGLang's qwen4 branch, b69214f "[Feat] Qwen4 day-0 support").
"""
from pathlib import Path

MARK = "gb10: Qwen4 LoRA dims"
OLD = ('class Qwen4ExpForConditionalGeneration(Qwen3VLForConditionalGeneration):\n'
       '    packed_modules_mapping = Qwen3_5ForCausalLM.packed_modules_mapping\n'
       '    hf_to_sglang_mapper = None\n')
NEW = OLD + (f'\n    # {MARK}\n'
             '    supported_lora_modules = Qwen3_5ForCausalLM.supported_lora_modules\n'
             '\n'
             '    def get_hidden_dim(self, module_name: str, layer_idx: int):\n'
             '        return self.model.get_hidden_dim(module_name, layer_idx)\n')


def apply(root=None):
    if root is None:
        import importlib.util
        root = Path(importlib.util.find_spec("sglang").origin).parent
    path = Path(root) / "srt/models/qwen4_exp.py"
    s = path.read_text()
    if MARK in s:
        return False
    if s.count(OLD) != 1:
        raise SystemExit(f"{path}: Qwen4ExpForConditionalGeneration's head is not as expected; "
                         "not the SGLang this patch was written for")
    if "def get_hidden_dim" in s.split(OLD, 1)[1].split("\nclass ", 1)[0]:
        raise SystemExit(f"{path}: Qwen4ExpForConditionalGeneration has its own get_hidden_dim now; "
                         "this patch is not needed (LORA_PATCH=0)")
    s = s.replace(OLD, NEW)
    compile(s, str(path), "exec")
    path.write_text(s)
    return True


if __name__ == "__main__":
    print("patched" if apply() else "already patched")
