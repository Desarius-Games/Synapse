"""Numerical acceptance for the untimed native and HF logit traces"""
import hashlib,json,sys
from pathlib import Path
import numpy as np
p=Path(__file__).parent
traces=Path(sys.argv[1])
cfg=json.load(open(p/'protocol.json'))
def sha(f):
    with open(f,'rb') as s: return hashlib.file_digest(s,'sha256').hexdigest()
def load(k):
    return [json.loads(row) for row in (p/f"{k}-check.jsonl").read_text().splitlines()]
a,b=load("native"),load("hf")
shape=(len(cfg['ids']),cfg['max_new_tokens'],cfg['expected_vocabulary'])
assert len(a)==len(b)==shape[0]
def array(k):
    f=traces/(k+'.f32')
    assert f.stat().st_size==np.prod(shape)*4
    x=np.memmap(f,dtype='<f4',mode='r',shape=shape)
    assert np.isfinite(x).all()
    return x
native=array('native')
hf=array('hf')
def comparison(x,y):
    d=np.abs(x-y)
    bad=d>cfg['atol']+cfg['rtol']*np.abs(y)
    return int(np.count_nonzero(bad)),float(np.max(d)),np.unravel_index(int(np.argmax(bad)),bad.shape) if bad.any() else None
diff=[]
for i in range(len(a)):
    x=native[i].astype(np.float64)
    y=hf[i].astype(np.float64)
    assert x.argmax(-1).tolist()==a[i]['tokens'] and y.argmax(-1).tolist()==b[i]['tokens']
    n,m,bad=comparison(x,y)
    diff.append(dict(prompt=i,tokens_equal=a[i]['tokens']==b[i]['tokens'],text_equal=a[i]['text']==b[i]['text'],
                     elements=x.size,outside=n,max_abs=m,l2_rel=float(np.linalg.norm(x-y)/np.linalg.norm(y)),
                     max_rel=float(np.max(np.abs(x-y)/np.maximum(np.abs(y),1.e-7))),first_bad=None if bad is None else list(map(int,bad))))
# Reject a deliberately corrupted logit with otherwise identical work
test=hf[0,0].copy()
test[0]+=1.0
assert comparison(test,hf[0,0])[0]==1
result=dict(shape=shape,limits={k:cfg[k] for k in ('atol','rtol')},finite=True,negative_control=True,
            traces={k:sha(traces/(k+'.f32')) for k in ('native','hf')},
            native_check=sha(p/'native-check.jsonl'),hf_check=sha(p/'hf-check.jsonl'),
            protocol=sha(p/'protocol.json'),reference=sha(p/'reference.py'),probe=sha(p/'trace.sh'),checker=sha(__file__),
            details=diff,identical_responses=sum(item['tokens_equal'] and item['text_equal'] for item in diff),
            total=sum(e['elements'] for e in diff),outside=sum(e['outside'] for e in diff),max_abs=max(e['max_abs'] for e in diff))
result['comparable']=result['identical_responses']==len(a) and not result['outside']
(p/'parity.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print({k:result[k] for k in ['shape','identical_responses','total','outside','max_abs','comparable']})
if not result['comparable']:sys.exit(1)
