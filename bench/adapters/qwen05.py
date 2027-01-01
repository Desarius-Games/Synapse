"""Offline CUDA FP32 PEFT comparison for the pinned, fully trained-through 0.5B base."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

os.environ["HF_HUB_OFFLINE"] = "1"
import torch
import torch.nn.functional as F
import transformers
import peft
from safetensors.torch import load_file, save_file

root = Path(__file__).resolve().parents[2]
spec = json.loads((root / "configs/qwen05-v1.json").read_text())
tol = spec["strict_parity"]
base = Path(os.environ.get("SYNAPSE_HOME", root/".synapse"))/"qwen05"
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(42)


def check_nf4(model):
    """Match the on-device bitsandbytes packets to the native archive, including nested scales."""
    import bitsandbytes as bnb
    cfg=json.loads((root/"configs/nf4-v1.json").read_text())["conversion"]
    assert cfg["bitsandbytes"]==bnb.__version__
    with (base/"nf4-v1.safetensors").open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==cfg["archive_sha256"]
    native=load_file(base/"nf4-v1.safetensors")
    names=set()
    for name,module in model.named_modules():
        if not isinstance(module,bnb.nn.Linear4bit):
            continue
        key=name.removeprefix("base_model.model.").removesuffix(".base_layer")+".weight"
        state=module.weight.quant_state
        assert state.nested and state.quant_type=="nf4" and state.blocksize==64 and state.state2.blocksize==256
        assert state.dtype==torch.float32 and not module.weight.requires_grad
        assert torch.equal(torch.cat((state.code,state.state2.code)).cpu(),native["synapse.nf4.v1"])
        items=(state.offset,state.state2.absmax,state.absmax,module.weight.data)
        packed=torch.cat([t.view(-1).view(torch.uint8) for t in items]).cpu()
        if not torch.equal(packed,native[key]):
            raise ValueError(f"Different NF4 packet {key}")
        names.add(key)
    assert len(names)==168
    return len(names)


def load_base(quantized=False):
    params=dict(local_files_only=True,attn_implementation="eager",dtype=torch.float32,use_cache=False)
    if quantized:
        params.update(device_map={"":"cuda:0"},quantization_config=transformers.BitsAndBytesConfig(
            load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float32))
    model=transformers.Qwen2ForCausalLM.from_pretrained(base,**params)
    if quantized:
        check_nf4(model)
        return model
    return model.cuda()


def run(d, export, quantized=False):
    with (base/"model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == spec["weights_sha256"]
    assert torch.cuda.is_available()
    model = peft.get_peft_model(load_base(quantized), peft.LoraConfig(
        task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.,
        target_modules=spec["lora"]["targets"], bias="none"))
    params = {name.removeprefix("base_model.model.").replace(".default.", "."): p
              for name,p in model.named_parameters() if p.requires_grad}
    initial = load_file(d/"initial.safetensors")
    assert len(params) == 24*7*2 and initial.keys() == params.keys()
    with torch.no_grad():
        for name,p in params.items():
            p.copy_(initial[name])
    optim = torch.optim.AdamW(params.values(), lr=1e-4, weight_decay=0., eps=1e-4,
                              betas=(0.9,0.999), foreach=False, fused=False)
    samples = [json.loads(row) for row in (d/"samples.jsonl").read_text().splitlines()]
    assert len(samples) == 4 and samples[0]["step"] == 1
    data = json.loads((d/"batches.json").read_text())
    fixture=json.loads((root/"fixtures/qwen05-batches.json").read_text())
    context=len(data[0]["ids"])
    assert context in [64,128,256,512]
    for row in fixture:
        row["ids"]+=[151643]*(context-64)
        row["labels"]+=[-100]*(context-64)
    assert data==fixture
    if quantized:
        cfg=json.loads((root/"configs/nf4-v1.json").read_text())
        assert (d/"adapter/base.sha256").read_text()==cfg["conversion"]["archive_sha256"]
        assert cfg["parity"]==tol
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    report = {"torch":torch.__version__, "transformers":transformers.__version__,"peft":peft.__version__,
              "model":spec["name"],"revision":spec["revision"],"device":torch.cuda.get_device_name(),
              "checks":{}}
    def check(key,a,b,atol,rtol=0.,limit=None):
        a,b = a.detach().cpu().double(), b.detach().cpu().double()
        assert a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
        delta = (a-b).abs()
        scale = b.norm().item()
        error = delta.norm().item()
        rel = error / max(scale,1e-9)
        count = int((delta > (atol+rtol*b.abs())).sum())
        ok = count == 0
        if limit is not None:
            ok = ok and error <= max(limit*scale,1e-7)
            if scale == 0:
                ok = ok and error == 0
        report["checks"][key] = dict(ok=ok, abs_max=delta.max().item(), rel_l2=rel,
                                    outside=count, elements=b.numel(), ref_norm=scale)
    for step, row in enumerate(samples,1):
        ids = torch.tensor(data[step-1]["ids"], device="cuda")
        labels = torch.tensor(data[step-1]["labels"], device="cuda")
        assert int((labels != -100).sum()) == row["targets"] and row["batch"] == step-1
        optim.zero_grad(set_to_none=True)
        logits = model(input_ids=ids[None],use_cache=False).logits[0]
        loss = F.cross_entropy(logits,labels)
        check(f"{step}/loss",torch.tensor(row["loss"]),loss,tol["loss_atol"])
        loss.backward()
        optim.step()
        if step not in tol["steps"]:
            continue
        if export:
            export.mkdir(parents=True,exist_ok=True)
            traces = {"logits":logits.contiguous()}
            for name,value in params.items():
                traces["grad."+name] = value.grad
                traces["m."+name] = optim.state[value]["exp_avg"]
                traces["weight."+name] = value.detach()
            save_file(traces, export/f"torch-{step}.safetensors")
        grad = load_file(d/f"backward-{step}.safetensors")
        state = load_file(d/f"update-{step}.safetensors")
        check(f"{step}/logits",grad.pop("logits"),logits,tol["logits_atol"],tol["logits_rtol"])
        assert params.keys() == grad.keys()
        for key,p in params.items():
            check(f"{step}/grad/{key}",grad[key],p.grad,1e-5,1e-4,tol["gradients_rel_l2"])
            check(f"{step}/weight/{key}",state[key],p,tol["weights_atol"],tol["weights_rtol"])
            check(f"{step}/delta/{key}",state[key]-initial[key],p.detach().cpu()-initial[key],
                  tol["weights_atol"],tol["weights_rtol"],tol["deltas_rel_l2"])
            check(f"{step}/m/{key}",state["m."+key],optim.state[p]["exp_avg"],1e-6,1e-4)
            check(f"{step}/v/{key}",state["v."+key],optim.state[p]["exp_avg_sq"],1e-7,1e-4)
    if quantized:
        import bitsandbytes as bnb
        report.update(context=context,bitsandbytes=bnb.__version__,matched_packets=check_nf4(model),
                      torch_peak_allocated=torch.cuda.max_memory_allocated(),torch_peak_reserved=torch.cuda.max_memory_reserved())
    adapter = peft.PeftModel.from_pretrained(load_base(quantized), str(d/"adapter"), is_trainable=False).eval()
    with torch.no_grad():
        check("import",adapter(input_ids=ids[None]).logits,model(input_ids=ids[None]).logits,
              tol["logits_atol"],tol["logits_rtol"])
        example = data[0]
        prefix_len = next(i+1 for i,t in enumerate(example["labels"]) if t != -100)
        prefix = torch.tensor(example["ids"][:prefix_len],device="cuda")[None]
        generated = adapter.generate(prefix,attention_mask=torch.ones_like(prefix),do_sample=False,
                                     use_cache=False,max_new_tokens=16,pad_token_id=151643)
        tokens = generated[0,prefix_len:].tolist()
        actual = json.loads(subprocess.check_output([root/"build/synapse-cuda","generate","--from",
                            d/"latest","--max-new-tokens","16","--greedy"]))["tokens"]
        tok = transformers.AutoTokenizer.from_pretrained(base,local_files_only=True)
        report["greedy"] = {"reference":tokens,"actual":actual,"decoded":tok.decode(actual)}
    failed = {k:v for k,v in report["checks"].items() if not v["ok"]}
    report["pass"] = not failed and tokens == actual
    (d/"parity.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(len(report["checks"]), "checks", len(failed), "failed", report["greedy"])
    for k in list(failed)[:8]:
        print(k,failed[k])
    return report["pass"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("--export",type=Path)
    parser.add_argument("--nf4",action="store_true")
    args = parser.parse_args()
    raise SystemExit(0 if run(args.directory,args.export,args.nf4) else 1)
