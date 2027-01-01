"""One outstanding request, a fresh process for each backend and repetition"""
import hashlib,json,os,resource,select,statistics,subprocess,sys,threading,time
from pathlib import Path
assert __debug__ and os.environ['HF_HUB_OFFLINE']=='1'
p=Path(__file__).parent
cfg=json.load(open(p/'protocol.json'))
gate=json.load(open(p/'parity.json'))
def sha(f):
    with open(f,'rb') as s: return hashlib.file_digest(s,'sha256').hexdigest()
for k,name in [('protocol','protocol.json'),('reference','reference.py'),('native_check','native-check.jsonl'),('hf_check','hf-check.jsonl'),('probe','trace.sh'),('checker','parity.py')]:
    assert sha(p/name)==gate[k]
assert gate['comparable'] and gate['negative_control'] and gate['outside']==0
for f,h in cfg['hashes'].items(): assert sha(f)==h
gold=[json.loads(line) for line in (p/'native-check.jsonl').read_text().splitlines()]
assert gold==[json.loads(line) for line in (p/'hf-check.jsonl').read_text().splitlines()]
ref_info=json.loads((p/'hf-check.log').read_text().splitlines()[-1])
device_query=['nvidia-smi','--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm','--format=csv,noheader,nounits']
def gpu():
    row=subprocess.check_output(device_query,text=True,timeout=10).strip()
    assert '\n' not in row
    vals=row.split(', ')
    return dict(zip(('mib','util','temp_c','power_w','sm_mhz'),[float(s) if s.replace('.','').isdigit() else s for s in vals]))
def rss(pid):
    r=Path('/proc')/str(pid)
    kb=sum(int(line.split()[1]) for line in (r/'status').read_text().splitlines() if line.startswith('VmRSS:'))
    for t in (r/'task').iterdir():
        try: children=(t/'children').read_text().split()
        except FileNotFoundError: continue
        for child in children:
            try: kb+=rss(child)
            except FileNotFoundError: pass
    return kb
def watch(proc,stop,samples,start):
    while not stop.is_set():
        try:
            t=time.perf_counter_ns()
            item=gpu()
            item.update(elapsed_ns=t-start,query_ns=time.perf_counter_ns()-t,rss_kib=rss(proc.pid))
            samples.append(item)
        except Exception as e:
            samples.append(dict(error=str(e)))
        stop.wait(.2)
def run(key,n):
    if key=='synapse':
        args=[cfg['binary'],'generate','--from',cfg['model']+'/latest','--stdin','--kv-cache','--greedy','--max-new-tokens',str(cfg['max_new_tokens'])]
    else:
        args=[os.environ.get('SYNAPSE_REFERENCE_PYTHON','.tools/reference/bin/python'),'-u',str(p/'reference.py'),'serve']
    name=f'{n}-{key}'
    print(time.strftime('%T'),'starting',name,flush=True)
    env=gpu()
    start=time.monotonic()
    log=p/(name+'.log')
    with log.open('x') as stderr,subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr) as worker:
        def request(i):
            data=(cfg['prompts'][i]+'\n').encode()
            t0=time.perf_counter_ns()
            worker.stdin.write(data)
            worker.stdin.flush()
            if not select.select([worker.stdout],[],[],240)[0]:raise TimeoutError(name)
            line=worker.stdout.readline()
            dt=time.perf_counter_ns()-t0
            assert line,(name,log.read_text()[-500:])
            res=json.loads(line)
            assert res==gold[i],(name,i,res)
            return dict(index=i,ns=dt,tokens=len(res['tokens']),response_sha256=hashlib.sha256(json.dumps(res,sort_keys=True).encode()).hexdigest())
        stop=threading.Event()
        th=None
        try:
            warm=[request(i) for i in cfg['warmup']]
            if key=='hf':
                info=json.loads(log.read_text().splitlines()[-1])
                for k in ('versions','attention','device','nf4','lora','embedding','head','dtype','tf32'):assert info[k]==ref_info[k]
                assert info['gen'].get('output_logits',False) is False
            print(time.strftime('%T'),'warmup verified',name,flush=True)
            samples=[]
            begin=time.perf_counter_ns()
            th=threading.Thread(target=watch,args=(worker,stop,samples,begin))
            th.start()
            timed=[request(i) for i in cfg['measured']]
            end=time.perf_counter_ns()
            stop.set()
            th.join()
            assert all('error' not in d for d in samples) and len(samples)>=5
            worker.stdin.close()
            assert worker.wait(timeout=45)==0
            assert not worker.stdout.read()
        finally:
            stop.set()
            if th is not None:th.join()
            if worker.poll() is None:worker.terminate()
    total_ns=sum(row['ns'] for row in timed)
    tokens=sum(row['tokens'] for row in timed)
    assert tokens==len(cfg['measured'])*cfg['max_new_tokens']
    result=dict(engine=key,pair=n,command=args,protocol=gate['protocol'],driver=sha(__file__),before=env,
        elapsed_process_s=time.monotonic()-start,warmup=warm,measured=timed,samples=samples,
        total_ns=total_ns,window_ns=end-begin,tokens=tokens,rate=tokens*1.e9/total_ns,peak_total_mib=max(r['mib'] for r in samples),
        peak_rss_kib=max(r['rss_kib'] for r in samples),passed=True)
    with (p/(name+'.json')).open('x') as out: print(json.dumps(result,indent=2),file=out)
    print(time.strftime('%T'),name,round(result['rate'],2),'generated tokens/s',result['peak_total_mib'],'MiB (device)',flush=True)
for n,pair in enumerate(cfg['pairs'],1):
    for engine in pair:
        run(engine,n)
