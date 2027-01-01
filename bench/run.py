"""Process-isolated, paired B03 CPU and B06 CUDA trials. Results are scoped to this fixture."""
import argparse
import csv
import hashlib
import html
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import tempfile

import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT/"bench/workloads/B03.json").read_text())
BIN = ROOT/"build/synapse"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_samples(path, batches, total):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if len(rows) != total:
        raise ValueError("incomplete sample series")
    for step,s in enumerate(rows):
        index = step % len(batches)
        targets = sum(x!=-100 for x in batches[index]["labels"])
        if (s["step"] != step+1 or s["batch"] != index or s["targets"]!=targets or targets==0
                or s["ns"]<=0 or not math.isfinite(s["loss"]) or not math.isfinite(s["ns"])):
            raise ValueError(f"invalid sample {step}")
    return rows


def summarize(rows, warm):
    window = rows[warm:]
    targets = sum(x["targets"] for x in window)
    ns = sum(x["ns"] for x in window)
    return dict(targets=targets,ns=ns,supervised_per_second=targets*1e9/ns,
                first_step_ms=rows[0]["ns"]/1e6,step_median_ms=statistics.median(r["ns"] for r in window)/1e6)


def compare(ref, path, total, rows, gold):
    cfg = SPEC["comparison"]
    reasons = []
    loss_error = max(abs(a["loss"]-b["loss"]) for a,b in zip(rows,gold,strict=True))
    for a,b in zip(rows,gold,strict=True):
        if abs(a["loss"]-b["loss"]) > cfg["loss_atol"]+cfg["loss_rtol"]*abs(b["loss"]):
            reasons.append(f"loss at step {a['step']}")
    x,y = [load_file(d/"state.safetensors") for d in (ref,path)]
    if x.keys()!=y.keys():
        raise ValueError("state names differ")
    for k in x:
        if x[k].shape!=y[k].shape or not np.isfinite(y[k]).all() or not np.allclose(
                x[k],y[k],atol=cfg["weights_atol"],rtol=cfg["weights_rtol"]):
            reasons.append(k)
    grads = load_file(ref/f"backward-{total}.safetensors")
    grads.pop("logits")
    got = load_file(path/"grad.safetensors" if (path/"grad.safetensors").exists()
                    else path/f"backward-{total}.safetensors")
    got.pop("logits",None)
    if grads.keys()!=got.keys():
        raise ValueError("gradient names differ")
    for k in grads:
        err = np.linalg.norm(got[k]-grads[k])
        if not math.isfinite(err) or err>max(1e-7,cfg["final_gradient_rel_l2"]*np.linalg.norm(grads[k])):
            reasons.append("gradient "+k)
    return dict(ok=not reasons, max_loss_error=loss_error, failures=reasons)


def report(out, records, engines, pairs, workload='B03'):
    gpu = workload=='B06'
    title = 'Qwen2.5-Coder 0.5B LoRA sulla 5090' if gpu else 'Tiny GPT su CPU'
    rates = {engine:[r["supervised_per_second"] for r in records if r["engine"]==engine] for engine in engines}
    summary = []
    for name in engines:
        samples = [r for r in records if r["engine"]==name]
        valid = all(r["parity"] for r in samples)
        item = dict(engine=name, comparable=valid, processes=pairs,
                    targets_per_second=round(statistics.median(rates[name]),2),
                    min_rate=round(min(rates[name]),2),max_rate=round(max(rates[name]),2),
                    ratio=None,ci95=None)
        if name!="synapse" and valid and pairs>=3:
            ratio = [a/b for a,b in zip(rates["synapse"],rates[name],strict=True)]
            rng = random.Random(42)
            boot = [statistics.median(rng.choices(ratio,k=pairs)) for _ in range(5000)]
            item.update(ratio=round(statistics.median(ratio),3),ci95=np.quantile(boot,[.025,.975]).round(3).tolist())
        summary.append(item)
    result = {"schema":1,"scope":workload+" "+title+", synchronized updates, exploratory",
              "records":records,"summary":summary}
    (out/"report.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    with (out/"report.csv").open("w") as f:
        writer=csv.DictWriter(f, list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    method = ("B06 LoRA rank 8, contesto 64, batch 1, FP32. Transformers con attenzione eager e AdamW fuso. "
              "Latenze esplorative con ingresso da host, lettura della loss e sincronizzazione ad ogni update. "
              "Sono esclusi caricamento, salvataggio e generazione. " if gpu else
              "B03 a un thread, FP32. Misura esplorativa dei soli aggiornamenti a regime. ")
    lines = ["# "+title,"",
             method+
             "Il rapporto divide i target/s di Synapse per quelli della riga. "
             "Intervalli bootstrap sulle coppie di processi. Campioni piccoli richiedono cautela.",
             "", "| Motore | Parità | Target/s mediani | Min | Max | Rapporto | IC 95% |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for s in summary:
        lines.append("| "+" | ".join(str(x) for x in [s["engine"],"OK" if s["comparable"] else "FAIL",
            s["targets_per_second"],s["min_rate"],s["max_rate"],s["ratio"] or "N/D",s["ci95"] or "N/D"])+" |")
    (out/"report.md").write_text("\n".join(lines)+"\n")
    page = '<!doctype html><meta charset="utf-8"><title>Synapse '+workload+'</title><style>body{font:16px system-ui;max-width:980px;margin:6vh auto;background:#102234;color:#f5fbff}td,th{padding:.8rem;text-align:right}td:first-child{text-align:left}tr:nth-child(even){background:#173550}</style>'
    page += '<h1>'+title+'</h1><p>'+html.escape(lines[2])+'</p><table>'
    for i,line in enumerate(lines[4:]):
        if i==1:
            continue
        tag="th" if i==0 else "td"
        page+="<tr>"+"".join(f"<{tag}>{html.escape(c)}</{tag}>" for c in line.strip("|").split("|"))+"</tr>"
    (out/"report.html").write_text(page+"</table>")
    print("\n".join(lines), flush=True)
    return all(r["parity"] for r in records)


def run(args):
    if args.workload=="B06":
        import qwen_pair
        return qwen_pair.run(args,digest,read_samples,summarize,report)
    engines = (args.engines or "synapse,torch-eager").split(",")
    if len(set(engines))!=len(engines) or "synapse" not in engines or set(engines)-set(SPEC["engines"]):
        raise ValueError("expected synapse and unique supported engines")
    warm,measured,pairs = SPEC["suite"][args.suite]
    total = warm+measured
    if args.dry_run:
        print(json.dumps({"spec":SPEC,"engines":engines,"processes":len(engines)*pairs}))
        return True
    folder = ROOT/"runs"
    folder.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="B03-",dir=folder))
    print("Evidence",out,flush=True)
    env = dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
               BLOOD_THREADS="1",TORCHINDUCTOR_COMPILE_THREADS="1",TORCHINDUCTOR_CACHE_DIR=str(out/"compile-cache"),
               PYTHONDONTWRITEBYTECODE="1")
    ref = out/"fixture"
    base = [str(BIN),"train","--profile",SPEC["profile"],"--seed","42","--steps",str(total),"--trace"]
    subprocess.run(base+["--out",str(ref)],env=env,check=True)
    batches = json.loads((ref/"batches.json").read_text())
    gold = read_samples(ref/"samples.jsonl",batches,total)
    manifest = dict(workload=SPEC,engines=engines,suite=args.suite,system=platform.uname()._asdict(),
                    executable=digest(BIN),runner=digest(Path(__file__)),fixture=digest(ref/"initial.safetensors"),
                    data=digest(ref/"batches.json"),adapter=digest(ROOT/"bench/adapters/time_torch.py"),
                    reference=digest(ROOT/"bench/adapters/reference.py"),cpu=next((x for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")),"unknown"))
    (out/"environment.json").write_text(json.dumps(manifest,indent=2)+"\n")
    rows=[]
    for rep in range(pairs):
        for name in (engines if rep%2==0 else reversed(engines)):
            dest=out/f"{name}-{rep}"
            cmd = (base+["--out",str(dest)]+(["--scalar"] if name=="synapse-scalar" else [])
                   if name.startswith("synapse") else
                   [sys.executable,str(ROOT/"bench/adapters/time_torch.py"),str(ref),str(dest),str(total),name])
            print(rep,name,flush=True)
            with (out/f"{name}-{rep}.log").open("w") as log:
                subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,
                               timeout=SPEC["budget_seconds_per_process"])
            if name.startswith("synapse"):
                for file in ("initial.safetensors","batches.json"):
                    if digest(dest/file)!=digest(ref/file):
                        raise ValueError("fixture mismatch")
            samples=read_samples(dest/"samples.jsonl",batches,total)
            parity=compare(ref,dest,total,samples,gold)
            (dest/"parity.json").write_text(json.dumps(parity,indent=2)+"\n")
            result=dict(engine=name,rep=rep,command=cmd,parity=parity["ok"],**summarize(samples,warm))
            (dest/"result.json").write_text(json.dumps(result,indent=2)+"\n")
            rows.append(result)
    return report(out,rows,engines,pairs)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workload",choices=["B03","B06"],default="B03")
    parser.add_argument("--suite",choices=["smoke","local"],default="smoke")
    parser.add_argument("--engines")
    parser.add_argument("--dry-run",action="store_true")
    raise SystemExit(0 if run(parser.parse_args()) else 1)
