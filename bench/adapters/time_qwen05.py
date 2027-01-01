"""One isolated process for a synchronized B06 latency trial, with a final numerical trace."""
import sys
import time
from pathlib import Path
import json

from qwen05 import base, spec, load_base, torch, peft, transformers, F, load_file, save_file, hashlib


def run(fixture, dest, steps):
    dest.mkdir()
    with (base/"model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest() == spec["weights_sha256"]
    cfg = spec["lora"]
    model = peft.get_peft_model(load_base(), peft.LoraConfig(
        task_type="CAUSAL_LM", r=cfg["rank"], lora_alpha=cfg["alpha"], lora_dropout=cfg["dropout"],
        target_modules=cfg["targets"], bias="none")).train()
    params = {name.removeprefix("base_model.model.").replace(".default.", "."): p
              for name,p in model.named_parameters() if p.requires_grad}
    initial = load_file(fixture/"initial.safetensors")
    assert len(params) == 24*7*2 and initial.keys() == params.keys()
    with torch.no_grad():
        for name,p in params.items():
            p.copy_(initial[name])
            assert p.dtype == torch.float32 and torch.equal(p.cpu(),initial[name])
    cfg = spec["adamw"]
    optim = torch.optim.AdamW(params.values(),lr=cfg["lr"],weight_decay=cfg["decay"],
                              betas=tuple(cfg["betas"]),eps=cfg["eps"],fused=True)
    data = json.loads((fixture/"batches.json").read_text())
    rows = []
    torch.cuda.synchronize()
    for i in range(steps):
        index = i%len(data)
        batch = data[index]
        start = time.perf_counter_ns()
        optim.zero_grad(set_to_none=True)
        ids = torch.tensor(batch["ids"],device="cuda")
        labels = torch.tensor(batch["labels"],device="cuda")
        logits = model(input_ids=ids[None],use_cache=False).logits[0]
        loss = F.cross_entropy(logits,labels)
        value = loss.item()
        loss.backward()
        optim.step()
        torch.cuda.synchronize()
        ns = time.perf_counter_ns()-start
        rows.append(dict(step=i+1,batch=index,loss=value,targets=sum(y!=-100 for y in batch["labels"]),ns=ns))
    (dest/"samples.jsonl").write_text("".join(json.dumps(s,allow_nan=False)+"\n" for s in rows))
    state,grads = {},{"logits":logits.detach().contiguous()}
    for name,p in params.items():
        assert optim.state[p]["step"].item() == steps
        grads[name] = p.grad
        state[name] = p.detach()
        state["m."+name] = optim.state[p]["exp_avg"]
        state["v."+name] = optim.state[p]["exp_avg_sq"]
    save_file(state,dest/"state.safetensors")
    save_file(grads,dest/f"backward-{steps}.safetensors")
    info = dict(device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
                transformers=transformers.__version__,peft=peft.__version__,fused=True,tf32=torch.backends.cuda.matmul.allow_tf32,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    print(json.dumps(info))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
