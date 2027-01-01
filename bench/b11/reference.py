"""Offline stock Transformers generation using the verified bitsandbytes model and native FP32 adapter"""
from pathlib import Path
import importlib.metadata as md
import sys, os, json
assert __debug__ and os.environ['HF_HUB_OFFLINE']=='1'
import torch, transformers
from safetensors.torch import load_file
import qwen7_fp32 as ref
p=Path(__file__).parent
cfg=json.loads((p/'protocol.json').read_text())
adapter=Path(cfg['model'])/'adapter'
trace=sys.argv[1]=='trace'
torch.manual_seed(cfg['seed'])
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
assert torch.cuda.device_count()==1
assert cfg["hashes"][str(adapter/'adapter_model.safetensors')]==ref.sha(adapter/'adapter_model.safetensors')
assert (adapter/'base.sha256').read_text()==ref.sha(ref.BASE/'nf4/parts.json')==ref.SPEC['manifest']
assert json.load(open(adapter/'synapse_base.json'))['compute']=='F32'
print('Loading verified Qwen7',file=sys.stderr,flush=True)
model=ref.load()
model.gradient_checkpointing_disable()
model.eval()
model.config.use_cache=True
assert not model.training and not model.is_gradient_checkpointing
assert not any(mod.training for mod in model.modules())
info=ref.check_packing(model)
assert info['checked']==196 and not info['mismatches'] and info['compute']=='torch.float32'
weights=load_file(adapter/'adapter_model.safetensors')
params={name.replace('.default.', '.'):w for name,w in model.named_parameters() if w.requires_grad}
assert len(params)==392 and weights.keys()==params.keys(),(list(params)[:2],list(weights)[:2])
with torch.no_grad():
    for key,w in params.items():
        assert w.dtype==weights[key].dtype==torch.float32 and w.is_cuda
        w.copy_(weights[key])
        assert torch.equal(w.cpu(),weights[key])
assert all(w.is_cuda for w in model.parameters())
model.requires_grad_(False)
del weights
tok=transformers.AutoTokenizer.from_pretrained(ref.BASE,local_files_only=True,trust_remote_code=False)
def encode(prompt):
    s=f"<|im_start|>system\nYou write game code.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    return tok(s,return_tensors="pt",add_special_tokens=False,return_token_type_ids=False,return_attention_mask=True)
for question,ids in zip(cfg['prompts'],cfg['ids']):
    assert encode(question).input_ids.tolist()==[ids]
settings=transformers.GenerationConfig(use_cache=True,do_sample=False,num_beams=1,
    max_new_tokens=cfg['max_new_tokens'],pad_token_id=151643,bos_token_id=151643,
    eos_token_id=[151645,151643],repetition_penalty=1.0,return_dict_in_generate=trace,output_logits=trace)
meta=dict(versions={k:md.version(k) for k in ('torch','transformers','peft','bitsandbytes','triton')},
          attention=model.config._attn_implementation,device=torch.cuda.get_device_name(),nf4=info,
          lora=len(params),embedding=str(model.get_input_embeddings().weight.dtype),head=str(model.get_output_embeddings().weight.dtype),
          dtype="float32",tf32=torch.backends.cuda.matmul.allow_tf32,gen=settings.to_diff_dict())
print(json.dumps(meta),file=sys.stderr,flush=True)
torch.cuda.synchronize()
@torch.inference_mode()
def generate(prompt):
    inputs=encode(prompt).to('cuda')
    start=inputs.input_ids.size(1)
    result=model.generate(**inputs,generation_config=settings)
    if trace:
        assert len(result.logits)==cfg['max_new_tokens']
        for logits in result.logits:
            assert logits.shape==(1,cfg['expected_vocabulary']) and logits.dtype==torch.float32
            dump.write(logits.cpu().contiguous().numpy().tobytes())
        result=result.sequences
    ids=result[0,start:].tolist()
    return dict(tokens=ids,text=tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False))
if trace:
    with open(Path(sys.argv[2])/'hf.f32','wb') as dump:
        for prompt in cfg['prompts']:print(json.dumps(generate(prompt)),flush=True)
else:
    for line in sys.stdin:
        print(json.dumps(generate(line.rstrip('\r\n')),ensure_ascii=False,separators=(',',':')),flush=True)
