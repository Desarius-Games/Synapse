"""Independent eager CPU reference. Only fixtures and observations cross the boundary."""
import argparse
import json
import os
import subprocess
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads((ROOT / "configs/tiny-v1.json").read_text())
LIMIT = SPEC["strict_parity"]
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def gpt(p, ids):
    def linear(x, key):
        return F.linear(x, p[key + ".weight"], p[key + ".bias"])

    def norm(x, key):
        return F.layer_norm(x, (64,), p[key + ".weight"], p[key + ".bias"], 1e-5)

    def split(t):
        return t.view(len(ids), 4, 16).transpose(0, 1)

    emb = p["model.embed_tokens.weight"]
    x = F.embedding(ids, emb) + p["model.positions.weight"][:len(ids)]
    for i in range(2):
        layer = f"model.layers.{i}."
        z = norm(x, layer + "input_layernorm")
        q, k, v = (split(linear(z, layer + f"self_attn.{part}_proj")) for part in "qkv")
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + linear(a.transpose(0, 1).reshape(len(ids), 64), layer + "self_attn.o_proj")
        h = norm(x, layer + "post_attention_layernorm")
        up = linear(h, layer + "mlp.up_proj")
        x = x + linear(F.gelu(up, approximate="tanh"), layer + "mlp.down_proj")
    return F.linear(norm(x, "model.norm"), emb)


def qwen(initial, adapter=None):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from peft import LoraConfig, PeftModel, get_peft_model

    config = Qwen2Config(vocab_size=260, hidden_size=64, intermediate_size=192,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=128, rms_norm_eps=1e-6, rope_theta=1e6,
                         tie_word_embeddings=False, use_cache=False, attention_dropout=0.,
                         bos_token_id=256, eos_token_id=257, pad_token_id=258,
                         attn_implementation="eager")
    model = Qwen2ForCausalLM(config)
    model.load_state_dict({k: v for k, v in initial.items() if ".lora_" not in k}, strict=True)
    if adapter:
        return PeftModel.from_pretrained(model, str(adapter), is_trainable=False).eval()
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.,
                           target_modules=SPEC["tiny-qwen-lora-cpu"]["targets"],
                           task_type="CAUSAL_LM", bias="none"))
    p = {k.removeprefix("base_model.model.").replace(".default.", "."): v
         for k, v in model.named_parameters() if v.requires_grad}
    assert p.keys() == {k for k in initial if ".lora_" in k}
    with torch.no_grad():
        for key in p:
            p[key].copy_(initial[key])
    return model, p


def engine(initial, lora):
    if lora:
        model, p = qwen(initial)
        groups = [{"params": list(p.values()), "weight_decay": 0.}]
        def forward(ids):
            return model(input_ids=ids[None], use_cache=False).logits[0]
    else:
        p = {k: v.clone().requires_grad_() for k, v in initial.items()}
        groups = [{"params": [v for v in p.values() if v.ndim == n], "weight_decay": wd}
                  for n, wd in [(1, 0.), (2, 0.01)]]
        def forward(ids):
            return gpt(p, ids)
    optimizer = torch.optim.AdamW(groups, lr=0.005 if lora else 0.003, eps=1e-4,
                                   betas=(0.9, 0.999), foreach=False, fused=False)
    return p, forward, optimizer


def compare(actual, expected, sensitive=False):
    a, b = actual.detach().double(), expected.detach().double()
    assert a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
    diff = (a - b).abs()
    outside = diff > LIMIT["atol"] + LIMIT["rtol"] * b.abs()
    norm = float(torch.linalg.vector_norm(b))
    err = float(torch.linalg.vector_norm(diff))
    rel = err / max(norm, LIMIT["zero_scale"])
    ok = not bool(outside.any())
    if sensitive:
        ok &= err <= max(LIMIT["zero_scale"], norm * LIMIT[sensitive])
        if norm == 0:
            ok &= err == 0
    return dict(ok=ok, abs_max=diff.max().item(), rel_l2=rel, outside=int(outside.sum()),
                elements=a.numel(), ref_norm=norm)


def run(directory, binary):
    info = json.loads((directory / "latest").read_text().splitlines()[0])
    logs = [json.loads(row) for row in (directory / "samples.jsonl").read_text().splitlines()]
    batches = json.loads((directory / "batches.json").read_text())
    assert logs[0]["step"] == 1 and len(logs) == info["step"] and info["step"] in LIMIT["steps"]
    initial = load_file(directory / "initial.safetensors")
    p, forward, optimizer = engine(initial, info["qwen"])
    report = {"engine": "transformers-peft" if info["qwen"] else "torch-eager",
              "version": torch.__version__, "device": "cpu", "checks": {}}
    checks = report["checks"]
    for step, row in enumerate(logs, 1):
        batch = batches[(step-1) % len(batches)]
        assert row["step"] == step and row["batch"] == (step-1) % len(batches)
        ids, labels = torch.tensor(batch["ids"]), torch.tensor(batch["labels"])
        assert row["targets"] == int((labels != -100).sum())
        optimizer.zero_grad(set_to_none=True)
        logits = forward(ids)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        checks[f"{step}/loss"] = compare(torch.tensor(row["loss"]), loss)
        optimizer.step()
        if step not in (1, info["step"]):
            continue
        grads = load_file(directory / f"backward-{step}.safetensors")
        state = load_file(directory / f"update-{step}.safetensors")
        checks[f"{step}/logits"] = compare(grads.pop("logits"), logits)
        assert grads.keys() == p.keys()
        for key, x in p.items():
            moment = optimizer.state[x]
            checks[f"{step}/grad/{key}"] = compare(grads[key], x.grad, "gradient_rel_l2")
            checks[f"{step}/weight/{key}"] = compare(state[key], x)
            checks[f"{step}/delta/{key}"] = compare(state[key]-initial[key], x-initial[key], "delta_rel_l2")
            for slot, sk in [("m", "exp_avg"), ("v", "exp_avg_sq")]:
                checks[f"{step}/{slot}/{key}"] = compare(state[slot+"."+key], moment[sk])
        for key in initial.keys()-p.keys():
            assert torch.equal(state[key], initial[key]), f"base changed {key}"
    assert not compare(torch.zeros_like(logits), logits, "gradient_rel_l2")["ok"]
    first = max(p.values(), key=lambda x: float(x.grad.norm()))
    assert not compare(torch.zeros_like(first.grad), first.grad, "gradient_rel_l2")["ok"]
    final = load_file(directory / "state.safetensors")
    assert final.keys() == state.keys() and all(torch.equal(final[k], v) for k,v in state.items())
    with torch.no_grad():
        if info["qwen"]:
            imported = qwen(initial, directory / "adapter")
            checks["peft/import"] = compare(imported(input_ids=ids[None]).logits[0], forward(ids))
        tokens = [256, *b"int tick"]
        greedy = []
        for _ in range(LIMIT["greedy_tokens"]):
            token = int(forward(torch.tensor(tokens))[-1].argmax())
            greedy.append(token)
            if token >= 256:
                break
            tokens.append(token)
        other = json.loads(subprocess.check_output([binary, "generate", "--from", directory / "latest",
                           "--prompt", "int tick", "--greedy", "--max-new-tokens", str(LIMIT["greedy_tokens"])]))
        report["greedy"] = {"reference":greedy, "actual":other["tokens"]}
    failed = {k:v for k,v in checks.items() if not v["ok"]}
    report["pass"] = not failed and other["tokens"] == greedy
    (directory / "parity.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["engine"], len(checks), "checks", len(failed), "failed", report["greedy"])
    for k in list(failed)[:8]:
        print(k, failed[k])
    return report["pass"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", nargs="+", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT/"build/synapse")
    args = parser.parse_args()
    raise SystemExit(0 if all([run(d,args.binary) for d in args.directory]) else 1)
