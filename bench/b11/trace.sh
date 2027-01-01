#!/usr/bin/env bash
# Build an isolated logit probe without touching the production engines
set -euo pipefail
p=$(dirname "$0")
tmp=$1
mkdir -p "$tmp"/{scripts,.tools}
cp -r src kernels cuda package.lock "$tmp/"
ln -s "$PWD/.tools/blood" "$tmp/.tools/blood"
cp scripts/build.sh "$tmp/scripts/"
python3 - "$tmp/cuda/src/inference.blood" <<'PY'
from pathlib import Path
import sys
path=Path(sys.argv[1])
s=path.read_text()
needle='        let vocab = if opt.sample'
assert s.count(needle)==1
path.write_text(s.replace(needle,'''        let raw_trace = std.bytes.Bytes.with_capacity(g.vocab*4)
        for v in logits { raw_trace.push_u32_le(v.to_bits()) }
        std.sys.Stdio.write_err_bytes(raw_trace.view_of())?
'''+needle))
PY
"$tmp/scripts/build.sh" cuda-session
python3 - "$p" "$tmp" <<'PY'
import json,sys,subprocess
from pathlib import Path
p,d=map(Path,sys.argv[1:])
cfg=json.load(open(p/'protocol.json'))
with open(p/'native-check.jsonl','x') as out, open(d/'native.f32','xb') as err:
    subprocess.run([d/'build/synapse-cuda-session','generate','--from',cfg['model']+'/latest','--stdin','--kv-cache','--greedy','--max-new-tokens',str(cfg['max_new_tokens'])],
        text=True,input='\n'.join(cfg['prompts'])+'\n',stdout=out,stderr=err,check=True,timeout=180)
assert (d/'native.f32').stat().st_size==len(cfg['prompts'])*cfg['max_new_tokens']*cfg['expected_vocabulary']*4
print('Native trace recorded')
PY
