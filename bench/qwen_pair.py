"""B06 paired latency trials with a numerical gate for every pair."""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT/"bench/workloads/B06.json").read_text())
BIN = ROOT/"build/synapse-cuda"
CONFIG = json.loads((ROOT/SPEC["configuration"]).read_text())
ADAPTER = ROOT/"bench/adapters/time_qwen05.py"


def compare(syn, hf, fixture, rows, steps):
    tol, cfg = CONFIG["strict_parity"],SPEC["comparison"]
    failures = []
    maxima = {}
    counts = {}
    def check(group, name, a, b, atol, rtol=0., limit=None):
        if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"invalid tensor {name}")
        diff = np.abs(a.astype(np.float64)-b)
        ok = bool(np.all(diff<=atol+rtol*np.abs(b)))
        maxima[group] = max(maxima.get(group,0.),float(diff.max()))
        counts[group] = counts.get(group,0)+1
        if limit is not None:
            err = float(np.sqrt(np.sum(diff**2)))
            scale = float(np.sqrt(np.sum(b.astype(np.float64)**2)))
            ok = ok and (err<=max(cfg["l2_floor"],limit*scale) if scale else err==0.)
        if not ok:
            failures.append(group+"/"+name)
    for i,(a,b) in enumerate(zip(rows["synapse"],rows["hf-peft"],strict=True)):
        check("loss",str(i+1),np.asarray(a["loss"]),np.asarray(b["loss"]),tol["loss_atol"])
    init = load_file(fixture/"initial.safetensors")
    x,y = [load_file(d/"state.safetensors") for d in (syn,hf)]
    ga,gb = [load_file(d/f"backward-{steps}.safetensors") for d in (syn,hf)]
    check("logits",str(steps),ga.pop("logits"),gb.pop("logits"),tol["logits_atol"],tol["logits_rtol"])
    if ga.keys()!=gb.keys() or ga.keys()!=init.keys() or x.keys()!=y.keys() or len(x)!=3*len(init):
        raise ValueError("state names differ")
    for k in init:
        check("gradient",k,ga[k],gb[k],cfg["grad_atol"],cfg["rtol"],tol["gradients_rel_l2"])
        check("weight",k,x[k],y[k],tol["weights_atol"],tol["weights_rtol"])
        check("delta",k,x[k]-init[k],y[k]-init[k],tol["weights_atol"],tol["weights_rtol"],tol["deltas_rel_l2"])
        for moment in ("m","v"):
            key = moment+"."+k
            check(moment,k,x[key],y[key],cfg[moment+"_atol"],cfg["rtol"])
    return dict(ok=not failures,checks=counts,abs_max=maxima,failures=failures)


def device_info():
    return subprocess.check_output(["nvidia-smi","--id=0","--query-gpu=name,driver_version,memory.used,temperature.gpu,utilization.gpu,power.limit",
                                   "--format=csv"],text=True,timeout=10)


def run(args, digest, read_samples, summarize, report):
    engines = SPEC["engines"]
    if args.engines and args.engines.split(",")!=engines:
        raise ValueError("B06 expects synapse,hf-peft")
    warm,count,pairs = SPEC["suite"][args.suite]
    total = warm+count
    if args.dry_run:
        print(json.dumps(dict(spec=SPEC,config=CONFIG,processes=pairs*2,setup_processes=1)))
        return True
    folder = ROOT/"runs"
    folder.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="B06-",dir=folder))
    print("Evidence",out,flush=True)
    env = dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",HF_HUB_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1")
    fixture = out/"fixture"
    base = [str(BIN),"train","--profile",SPEC["profile"],"--seed",str(SPEC["seed"]),"--data",SPEC["data"]]
    budget = SPEC["budget_seconds_per_process"]
    subprocess.run(base+["--steps","1","--out",str(fixture)],env=env,check=True,timeout=budget,cwd=ROOT)
    batches = json.loads((fixture/"batches.json").read_text())
    if batches!=json.loads((ROOT/"fixtures/qwen05-batches.json").read_text()):
        raise ValueError("unexpected data")
    manifest = dict(workload=SPEC,config=CONFIG,suite=args.suite,system=platform.uname()._asdict(),
                    executable=digest(BIN),runner=digest(Path(__file__)),fixture=digest(fixture/"initial.safetensors"),
                    data=digest(fixture/"batches.json"),adapter=digest(ADAPTER),device=device_info())
    (out/"environment.json").write_text(json.dumps(manifest,indent=2)+"\n")
    records=[]
    for rep in range(pairs):
        rows,dirs,items = {},{},{}
        for name in (engines if rep%2==0 else reversed(engines)):
            dest = dirs[name] = out/f"{name}-{rep}"
            cmd = (base+["--steps",str(total),"--trace","--out",str(dest)] if name=="synapse" else
                   [sys.executable,str(ADAPTER),str(fixture),str(dest),str(total)])
            print(rep,name,flush=True)
            device = device_info()
            with (out/f"{name}-{rep}.log").open("w") as log:
                subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=budget,cwd=ROOT)
            if name=="synapse":
                for file in ("initial.safetensors","batches.json"):
                    if digest(dest/file)!=digest(fixture/file):
                        raise ValueError("fixture mismatch")
            rows[name] = read_samples(dest/"samples.jsonl",batches,total)
            details = json.loads((out/f"{name}-{rep}.log").read_text().splitlines()[-1])
            items[name] = dict(engine=name,rep=rep,command=cmd,device_before=device,details=details,**summarize(rows[name],warm))
        parity = compare(dirs["synapse"],dirs["hf-peft"],fixture,rows,total)
        print("parity",parity["ok"],"failures",len(parity["failures"]),parity["failures"][:2],flush=True)
        for name in engines:
            result = dict(**items[name],parity=parity["ok"])
            (dirs[name]/"parity.json").write_text(json.dumps(parity,indent=2)+"\n")
            (dirs[name]/"result.json").write_text(json.dumps(result,indent=2)+"\n")
            records.append(result)
    return report(out,records,engines,pairs,workload="B06")
