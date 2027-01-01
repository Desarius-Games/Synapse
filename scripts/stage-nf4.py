"""Offline one-time conversion from pinned Qwen BF16. No training or remote model code."""
from pathlib import Path
import hashlib
import json
import os
import tempfile
import shutil
import torch
import bitsandbytes as bnb
from safetensors.torch import load_file, save_file

root=Path(__file__).resolve().parents[1]
folder=Path(os.environ.get("SYNAPSE_HOME",root/".synapse"))/"qwen05"
base=json.loads((root/"configs/qwen05-v1.json").read_text())
dest=folder/"nf4-v1.safetensors"
config=root/"configs/nf4-v1.json"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def raw(t):
    return t.detach().contiguous().view(-1).view(torch.uint8).cpu()


def main():
    if not torch.cuda.is_available() or bnb.__version__!="0.48.2" or torch.__version__!="2.10.0+cu128":
        raise RuntimeError("Expected the pinned CUDA reference environment")
    source=folder/"model.safetensors"
    if sha(source)!=base["weights_sha256"]:
        raise ValueError("unverified input")
    if shutil.disk_usage(folder).free < 1100*2**20:
        raise RuntimeError("insufficient free disk space")
    torch.set_num_threads(1)
    weights=load_file(source)
    tensors={}
    info={}
    for name,value in sorted(weights.items()):
        if value.ndim!=2 or name=="model.embed_tokens.weight":
            tensors[name]=value
            continue
        assert name.split(".")[-2] in base["lora"]["targets"]
        assert value.numel()%16384==0 and value.dtype==torch.bfloat16
        q,state=bnb.functional.quantize_nf4(value.cuda().float(),blocksize=64,compress_statistics=True)
        assert state.nested and state.state2.blocksize==256 and state.state2.dtype==torch.float32
        assert state.absmax.dtype==torch.uint8 and torch.isfinite(state.offset)
        tables=torch.cat((state.code,state.state2.code)).cpu()
        assert torch.equal(tensors.setdefault("synapse.nf4.v1",tables),tables)
        packed=torch.cat([raw(t) for t in (state.offset,state.state2.absmax,state.absmax,q)])
        tensors[name]=packed
        unpacked=bnb.functional.dequantize_nf4(q,quant_state=state)
        info[name]=dict(shape=list(value.shape),packed=hashlib.sha256(packed.numpy()).hexdigest(),
                        decoded=hashlib.sha256(unpacked.cpu().numpy()).hexdigest())
    assert len(info)==168 and tensors["synapse.nf4.v1"].numel()==272
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        file=Path(temp)/dest.name
        save_file(tensors,file)
        digest=sha(file)
        details=dict(source_sha256=base["weights_sha256"],archive_sha256=digest,bytes=file.stat().st_size,
                     layers=len(info),version=1,torch=torch.__version__,bitsandbytes=bnb.__version__,
                     block=64,nested_block=256,source_type="BF16",quantization_input="F32",decoded_type="F32")
        print(json.dumps(details),flush=True)
        if config.exists() and details!=json.loads(config.read_text())["conversion"]:
            raise ValueError("converter output differs from pinned base")
        if dest.exists():
            if sha(dest)!=digest:
                raise ValueError("existing file differs, refusing to overwrite")
        else:
            file.replace(dest)
        metadata=folder/"nf4-v1.json"
        if not metadata.exists():
            (Path(temp)/"meta").write_text(json.dumps({"conversion":details,"tensors":info},indent=2)+"\n")
            (Path(temp)/"meta").replace(metadata)
        else:
            assert json.loads(metadata.read_text())=={"conversion":details,"tensors":info}


if __name__=="__main__":
    main()
