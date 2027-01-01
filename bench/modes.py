"""Measure one change at a time on a single GPU, or recalculate the published examples."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BIN = 'build/synapse-cuda-session'


def require(test, reason):
    if not test:
        raise ValueError(reason)


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def train(dest, *args):
    log = subprocess.check_output([BIN, *args, '--out', dest], text=True)
    stats = json.loads(log.splitlines()[-1])
    return dict(arena_bytes=stats['arena_bytes'], step=stats['step'], state=digest(dest/'state.safetensors'))


def run_test(name, out):
    if name == 'memory':
        cmd = ['train','--profile','qwen05-qlora-cuda','--seed','42','--steps','4',
               '--data','fixtures/game-code.jsonl','--context','128']
        return dict(full=train(out/'full',*cmd), saved=train(out/'saved',*cmd,'--checkpointing'))
    if name == 'restart':
        cmd = ['train','--profile','qwen7-qlora-cuda','--bf16','--seed','42',
               '--data','fixtures/context-4096.jsonl','--context','4096']
        whole = train(out/'whole',*cmd,'--steps','2')
        train(out/'first',*cmd,'--steps','1')
        resumed = train(out/'resumed','resume','--from',out/'first/latest','--additional-steps','1')
        for file in ('latest','batches.json','adapter/adapter_model.safetensors'):
            require(digest(out/'whole'/file) == digest(out/'resumed'/file), 'restart mismatch '+file)
        return dict(whole=whole, resumed=resumed)
    latest = subprocess.check_output(['bash','scripts/checkpoint.sh','7b'],text=True).strip()
    rows = [json.loads(s) for s in Path('fixtures/game-static.jsonl').read_text().splitlines()]
    prompts = [s['prompt'] for s in rows if s['split']=='test']
    require(len(prompts)==8,'unexpected prompt set')
    answers = []
    data = {}
    for mode, flags in [('full',[]),('cached',['--kv-cache'])]:
        proc = subprocess.run([BIN,'generate','--from',latest,'--max-new-tokens','48','--stdin',
                               '--stats','--greedy',*flags],input='\n'.join(prompts)+'\n',
                              check=True,text=True,capture_output=True,timeout=300)
        responses = [json.loads(s) for s in proc.stdout.splitlines()]
        ready,*stats = [json.loads(s) for s in proc.stderr.splitlines()]
        require(len(responses)==len(stats)==len(prompts),'incomplete responses')
        require((ready['kv_bytes']>0)==bool(flags),'incorrect mode')
        require(all(len(r['tokens'])==s['tokens'] for r,s in zip(responses,stats)), 'token count')
        answers.append(responses)
        data[mode] = [dict(tokens=s['tokens'],decode_ns=s['decode_ns'],prefill_ns=s['prefill_ns'],
                           prompt_tokens=s['prompt_tokens']) for s in stats]
    require(answers[0] == answers[1], 'different tokens or text')
    data['matching_tokens'] = sum(len(r['tokens']) for r in answers[0])
    return data


def summarize(name, d):
    if name == 'cache':
        a,b = d['full'],d['cached']
        require(len(a)==len(b)==8 and all(x['tokens']==y['tokens'] and x['prompt_tokens']==y['prompt_tokens']
                for x,y in zip(a,b)), 'different lengths')
        require(all(r['tokens']>1 and r['decode_ns']>0 for r in a+b),'invalid decode sample')
        tokens = sum(x['tokens'] for x in a)
        require(tokens == d['matching_tokens'], 'unverified tokens')
        x,y = [(tokens-len(group))*1e9/sum(r['decode_ns'] for r in group) for group in (a,b)]
        print(f'KV cache: {x:.2f} -> {y:.2f} tokens/s ({y/x:.3f}x), {tokens} matching tokens')
    else:
        a,b = (d['full'],d['saved']) if name=='memory' else (d['whole'],d['resumed'])
        require(a['state']==b['state'] and len(a['state'])==64, 'different state')
        require(a['step']==b['step']==(4 if name=='memory' else 2), 'step count')
        x,y = a['arena_bytes'],b['arena_bytes']
        require(min(x,y)>0, 'arena size')
        if name=='memory':
            print(f'Activation checkpointing: {x:,} -> {y:,} bytes ({100*(1-y/x):.2f}% less), matching state')
        else:
            print(f'7B at 4096: matching full and 1+1 state, {x/(2**30):.2f} GiB arena')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',choices=['memory','cache','restart'])
    args = parser.parse_args()
    os.chdir(ROOT)
    if not args.run:
        for folder in ('bench/results','bench/results/reproduction'):
            print(folder)
            data = json.loads((Path(folder)/'modes.json').read_text())
            require(set(data)=={'cache','memory','restart'}, 'missing run')
            for name, result in data.items():
                summarize(name,result)
        prefill=json.loads(Path('bench/results/prefill.json').read_text())
        for mode in ('full','cached'):
            require([r['prompt_tokens'] for r in prefill[mode]] == [4018,21,4018], 'prefill order')
            print(mode, 'long prompt seconds', [round(r['prefill_ns']/1e9,2) for r in prefill[mode][::2]])
        return
    if not Path(BIN).is_file():
        subprocess.run(['bash','scripts/build.sh','cuda-session'],check=True)
    os.environ.setdefault('SYNAPSE_ARENA_MIB','25600')
    Path('runs').mkdir(exist_ok=True)
    folder=Path(tempfile.mkdtemp(prefix=args.run+'-',dir='runs'))
    print('Evidence', folder, flush=True)
    result=run_test(args.run, folder)
    summarize(args.run,result)
    (folder/'result.json').write_text(json.dumps({args.run:result},indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
