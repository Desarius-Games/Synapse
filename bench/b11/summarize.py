"""Audit raw request samples, keeping each process pair as a statistical unit"""
from pathlib import Path
import collections, hashlib,itertools,json,math,statistics,sys

assert __debug__
p=Path(__file__).parent
def sha(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def load(name):
    return json.loads((p/name).read_text())
cfg=load('protocol.json')
gate=load('parity.json')
def quantile(values,fraction):
    return sorted(values)[math.ceil(fraction*len(values))-1]
def stats(seq):
    return dict(median=statistics.median(seq),minimum=min(seq),maximum=max(seq),n=len(seq))
def bootstrap_paired(ratios):
    # Enumerate all 3^3 ordered resamples, with replacement
    draws=[statistics.median(v) for v in itertools.product(ratios,repeat=len(ratios))]
    return [quantile(draws,x) for x in (.025,.975)]
def read_lines(name):
    return [json.loads(l) for l in (p/name).read_text().splitlines()]
expected=read_lines('native-check.jsonl')
assert expected==read_lines('hf-check.jsonl')
digests=[hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest() for d in expected]
assert len(expected)==len(cfg['ids'])==len(cfg['prompts'])==8
assert gate['total']==sum(len(d['tokens']) for d in expected)*cfg['expected_vocabulary']
assert gate['protocol']==sha(p/'protocol.json') and gate['reference']==sha(p/'reference.py')
assert gate['checker']==sha(p/'parity.py') and gate['probe']==sha(p/'trace.sh')
assert gate['native_check']==sha(p/'native-check.jsonl') and gate['hf_check']==sha(p/'hf-check.jsonl')
assert gate['comparable'] and not gate['outside'] and gate['finite'] and gate['negative_control']
assert all(r['tokens_equal'] and r['text_equal'] and r['outside']==0 for r in gate['details'])
assert all(sha(f)==digest for f,digest in cfg['hashes'].items())
meta=json.loads((p/'hf-check.log').read_text().splitlines()[-1])
assert meta['nf4']['checked']==196 and not meta['nf4']['mismatches'] and meta['lora']==392
assert meta['attention']=='eager' and not meta['tf32'] and meta['dtype']=='float32'
assert meta['versions']==load('checked-versions.json')
def check_request(r,index):
    assert r['index']==index and r['ns']>0
    assert r['tokens']==cfg['max_new_tokens']==len(expected[index]['tokens'])
    assert r['response_sha256']==digests[index]
def reject_modified(r):
    for key,val in [('tokens',0),('response_sha256','altered'),('index',1),('ns',0)]:
        try:check_request({**r,key:val},0)
        except AssertionError:continue
        raise AssertionError('Accepted malformed '+key)
def row(name,j):
    d=load(f'{j}-{name}.json')
    assert d['protocol']==gate['protocol'] and d['engine']==name and d['passed'] and d['pair']==j
    assert d['driver']==sha(p/'measure.py')
    if name=='synapse':
        assert d['command']==[cfg['binary'],'generate','--from',cfg['model']+'/latest','--stdin','--kv-cache','--greedy','--max-new-tokens',str(cfg['max_new_tokens'])]
    else:
        assert d['command'][-1]=='serve' and Path(d['command'][-2]).name=='reference.py'
        actual=json.loads((p/f'{j}-hf.log').read_text().splitlines()[-1])
        for k in ('versions','nf4','lora','device','head','embedding','attention','tf32','dtype'):
            assert actual[k]==meta[k]
        assert actual['gen']['max_new_tokens']==cfg['max_new_tokens']
    for group in ('warmup','measured'):
        assert len(d[group])==len(cfg[group])
        for r,i in zip(d[group],cfg[group]):check_request(r,i)
    reject_modified(d['measured'][0])
    x=d['measured']
    y=d['samples']
    total=sum(r['ns'] for r in x)
    tokens=sum(r['tokens'] for r in x)
    assert total==d['total_ns'] and tokens==d['tokens'] and 0<total<=d['window_ns']
    assert math.isclose(tokens*1e9/total,d['rate'])
    assert len(y)>=5 and all(0<=s['elapsed_ns']<d['window_ns'] for s in y)
    assert max(r['mib'] for r in y)==d['peak_total_mib'] and max(r['rss_kib'] for r in y)==d['peak_rss_kib']
    lat=[r['ns']/1e6 for r in x]
    intervals=[(b['elapsed_ns']-a['elapsed_ns'])/1e6 for a,b in zip(y,y[1:])]
    return dict(pair=j,engine=name,tokens=tokens,requests=len(lat),rate=d['rate'],total_s=total/1e9,
                median_ms=statistics.median(lat),p95_ms=quantile(lat,.95),p99_ms=None,
                wall_s=d['window_ns']/1e9,peak_mib=d['peak_total_mib'],peak_rss_mib=d['peak_rss_kib']/1024,
                samples=len(y),interval_ms=stats(intervals),before=d['before'],
                temperature=stats([r['temp_c'] for r in y]),utilization=stats([r['util'] for r in y]))
def summarize():
    by_engine=collections.defaultdict(list)
    ratios=[]
    for j,pair in enumerate(cfg['pairs'],1):
        for name in pair:
            by_engine[name].append(row(name,j))
        ratios.append(by_engine['synapse'][-1]['rate']/by_engine['hf'][-1]['rate'])
    res={}
    for name,runs in by_engine.items():
        sampled=[x for j in range(1,len(runs)+1) for x in load(f'{j}-{name}.json')['measured']]
        times=[r['ns']/1e6 for r in sampled]
        res[name]=dict(rates=stats([r['rate'] for r in runs]),median_ms=statistics.median(times),
                       p95_ms=quantile(times,.95),p99_ms=None,requests=len(sampled),
                       tokens=sum(x['tokens'] for x in sampled),peak_mib=stats([r['peak_mib'] for r in runs]),
                       peak_rss_mib=stats([r['peak_rss_mib'] for r in runs]),runs=runs)
    assert len(ratios)==3
    return dict(execution='PASS',parity='PASS',scope='B11 short, paired, exploratory',engines=res,protocol_sha256=gate['protocol'],
                stats='All 27 bootstrap resamples of the three paired process rates, nearest rank, not a population guarantee',
                ratios=ratios,median_ratio=statistics.median(ratios),ci95=bootstrap_paired(ratios),
                median_time_saving_pct=statistics.median(100*(1-1/r) for r in ratios))
if __name__=='__main__':
    if len(sys.argv)>1:
        print(row(sys.argv[1],int(sys.argv[2])))
    else:
        result=summarize()
        js=json.dumps(result,indent=2,allow_nan=False)+'\n'
        if (p/'summary.json').exists():assert load('summary.json')==result
        else:(p/'summary.json').write_text(js)
        print({k:v for k,v in result.items() if k!='engines'})
        for k,r in result['engines'].items():print(k,{a:b for a,b in r.items() if a!='runs'})
