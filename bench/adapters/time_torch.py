"""Time dense Tiny GPT on the CPU. The optional compiler covers the model and its backward."""
import json
from pathlib import Path
import sys
import time
from reference import engine, torch, F, load_file
from safetensors.torch import save_file

source, dest = map(Path, sys.argv[1:3])
total = int(sys.argv[3])
params, forward, opt = engine(load_file(source/"initial.safetensors"),False)
inputs = [(torch.tensor(b["ids"]),torch.tensor(b["labels"])) for b in json.loads((source/"batches.json").read_text())]
if sys.argv[4] == "torch-compile":
    forward = torch.compile(forward, backend="inductor", fullgraph=True, dynamic=False)
records = []
for i in range(total):
    ids, labels = inputs[i%len(inputs)]
    start = time.perf_counter_ns()
    opt.zero_grad(set_to_none=True)
    scores = forward(ids)
    loss = F.cross_entropy(scores, labels)
    loss.backward()
    opt.step()
    elapsed = time.perf_counter_ns()-start
    records.append(dict(step=i+1, batch=i%len(inputs), targets=int((labels!=-100).sum()),
                        loss=float(loss.detach()), ns=elapsed))
dest.mkdir()
state = {}
for k,v in params.items():
    state[k]=v.detach()
    state["m."+k]=opt.state[v]["exp_avg"]
    state["v."+k]=opt.state[v]["exp_avg_sq"]
save_file(state,dest/"state.safetensors")
save_file({k:v.grad for k,v in params.items()}, dest/"grad.safetensors")
(dest/"samples.jsonl").write_text("".join(json.dumps(s)+"\n" for s in records))
