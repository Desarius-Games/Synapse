"""Compare native adjoints to objective differences in an independent FP64 decoder."""
import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"bench/adapters"))
from reference import F, gpt, load_file

def dense_qwen(p, ids):
    # Keep every reduction in double, including RMS and attention softmax
    def norm(x, key):
        return x*torch.rsqrt((x*x).mean(-1, keepdim=True)+1e-6)*p[key+".weight"]

    def linear(x, key):
        low = F.linear(x, p[key+".lora_A.weight"])
        return F.linear(x, p[key+".weight"],p.get(key+".bias"))+2*F.linear(low,p[key+".lora_B.weight"])

    t=len(ids)
    angles = torch.outer(torch.arange(t,dtype=torch.double), 1e6**(-torch.arange(8,dtype=torch.double)/8))
    def rotate(x):
        a,b = x.chunk(2,-1)
        return torch.cat((a*angles.cos()-b*angles.sin(),b*angles.cos()+a*angles.sin()),-1)
    x=F.embedding(ids,p["model.embed_tokens.weight"])
    mask=torch.ones((t,t),dtype=torch.bool).triu(diagonal=1)
    for i in range(2):
        layer=f"model.layers.{i}."
        z=norm(x,layer+"input_layernorm")
        q,k,v=(linear(z,layer+f"self_attn.{name}_proj").reshape(t,-1,16).transpose(0,1) for name in "qkv")
        score=rotate(q)@rotate(k).repeat_interleave(2,dim=0).transpose(-2,-1)/4
        attended=score.masked_fill(mask,-torch.inf).softmax(-1)@v.repeat_interleave(2,dim=0)
        x=x+linear(attended.transpose(0,1).reshape(t,64),layer+"self_attn.o_proj")
        h=norm(x,layer+"post_attention_layernorm")
        act=F.silu(linear(h,layer+"mlp.gate_proj"))*linear(h,layer+"mlp.up_proj")
        x=x+linear(act,layer+"mlp.down_proj")
    return F.linear(norm(x,"model.norm"),p["lm_head.weight"])


def check(folder, lora):
    start=load_file(folder/"initial.safetensors")
    native=load_file(folder/"backward-1.safetensors")
    batch=json.loads((folder/"batches.json").read_text())[0]
    ids=torch.tensor(batch["ids"])
    labels=torch.tensor(batch["labels"])
    if lora:
        tensors={k:x.double() for k,x in start.items()}
        params={k:x for k,x in tensors.items() if ".lora_" in k}
        def objective():
            return F.cross_entropy(dense_qwen(tensors,ids),labels).item()
    else:
        params={k:x.double() for k,x in start.items()}
        def objective():
            return F.cross_entropy(gpt(params,ids),labels).item()
    gen=torch.Generator().manual_seed(42)
    largest=0.
    with torch.no_grad():
        for key,x in params.items():
            save=x.clone()
            direction=torch.randn(x.shape,dtype=torch.float64,generator=gen)
            direction/=direction.norm()
            inner=(direction*native[key].double()).sum().item()
            estimates=[]
            for h in (1e-4,5e-5):
                x.copy_(save+h*direction)
                plus=objective()
                x.copy_(save-h*direction)
                minus=objective()
                estimates.append((plus-minus)/(2*h))
            x.copy_(save)
            error=max(abs(v-inner) for v in estimates)
            assert error < 1e-6+1e-3*abs(inner),(key,inner,estimates)
            largest=max(largest,error)
    print("PASS FP64",folder.name,len(params),"directions, maximum absolute error",largest)


def accumulation():
    torch.manual_seed(42)
    x=torch.randn(11,4,dtype=torch.double)
    y=torch.arange(11)%3
    w=torch.randn(4,3,dtype=torch.double,requires_grad=True)
    reference=torch.autograd.grad(F.cross_entropy(x@w,y),w)[0]
    offset=0
    sums=[]
    for group in [[1,0],[3,7]]:
        grad=torch.zeros_like(w)
        for count in group:
            stop=offset+count
            loss=F.cross_entropy(x[offset:stop]@w,y[offset:stop],reduction="sum")
            grad+=torch.autograd.grad(loss,w)[0]
            offset=stop
        sums.append(grad)
    torch.testing.assert_close(sum(sums)/11,reference,atol=1e-13,rtol=0.)
    assert not torch.allclose((sums[0]+sums[1]/10)/2,reference)
    print("PASS reference normalization [1,0] [3,7] denominator 11, simulation only")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("regression",type=Path)
    folder=parser.parse_args().regression
    check(folder/"tiny-gpt-1",False)
    check(folder/"tiny-qwen-lora-1",True)
    accumulation()
