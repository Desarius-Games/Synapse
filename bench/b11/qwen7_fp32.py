"""Only the offline Transformers FP32 reference used by the short inference trial."""
import hashlib
import json
import os
from pathlib import Path

import bitsandbytes as bnb
import peft
from safetensors.torch import load_file
import torch
import transformers

ROOT = Path.cwd()
SPEC = json.loads((ROOT / "configs/qwen7-trial.json").read_text())
BASE = Path(os.environ.get("SYNAPSE_HOME", ROOT / ".synapse")) / "qwen7"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load():
    opts = SPEC["lora"]
    lora = dict(r=opts["rank"], lora_alpha=opts["alpha"], target_modules=opts["targets"],
                lora_dropout=0.0, bias="none")
    config = transformers.BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float32)
    model = transformers.Qwen2ForCausalLM.from_pretrained(
        BASE, local_files_only=True, trust_remote_code=False, use_cache=False, dtype=torch.float32,
        attn_implementation="eager", device_map={"": 0}, quantization_config=config)
    return peft.get_peft_model(model, peft.LoraConfig(task_type="CAUSAL_LM", **lora))


def check_packing(model):
    # Compare offsets, nested scales, codes and payload before generation
    parts = json.loads((BASE / "nf4/parts.json").read_text())
    packets = {}
    for name, layer in model.named_modules():
        if isinstance(layer, bnb.nn.Linear4bit):
            key = name.removeprefix("base_model.model.").removesuffix(".base_layer") + ".weight"
            packets[key] = layer
    assert len(packets) == 196
    mismatches = []
    visited = set()
    for i, part in enumerate(parts[:28]):
        path = BASE / f"nf4/{i}.safetensors"
        assert sha(path) == part["sha256"]
        native = load_file(path)
        for key in native:
            if key not in packets:
                continue
            layer = packets[key]
            state = layer.weight.quant_state
            assert not layer.weight.requires_grad and state.quant_type == "nf4" and state.nested
            assert state.blocksize == 64 and state.state2.blocksize == 256
            assert torch.equal(torch.cat((state.code, state.state2.code)).cpu(), native["synapse.nf4.v1"])
            seq = (state.offset, state.state2.absmax, state.absmax, layer.weight.data)
            raw = torch.cat([x.contiguous().view(-1).view(torch.uint8) for x in seq]).cpu()
            if not torch.equal(raw, native[key]):
                mismatches.append(key)
            visited.add(key)
    assert visited == packets.keys()
    return {"checked": len(visited), "mismatches": mismatches,
            "state_dtype": str(state.dtype), "compute": str(layer.compute_dtype)}
