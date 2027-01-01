"""Offline optional conversion of the pinned 7B model to layer-wise Synapse NF4."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import bitsandbytes as bnb
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
FOLDER = Path(os.environ.get("SYNAPSE_HOME", ROOT / ".synapse")) / "qwen7"
LOCK = json.loads((ROOT / "configs/qwen7-source.json").read_text())
PIN = ROOT / "configs/qwen7-nf4.json"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def raw(value):
    return value.detach().contiguous().view(-1).view(torch.uint8).cpu()


def main():
    if not torch.cuda.is_available() or torch.__version__ != "2.10.0+cu128" or bnb.__version__ != "0.48.2":
        raise RuntimeError("The pinned reference environment with CUDA is required")
    if shutil.disk_usage(FOLDER).free < 7 * 2**30:
        raise OSError("Insufficient free disk space")
    for filename, meta in LOCK["files"].items():
        if sha(FOLDER / filename) != meta["sha256"]:
            raise ValueError(f"Unexpected source digest for {filename}")
    torch.set_num_threads(1)
    mapping = json.loads((FOLDER / "model.safetensors.index.json").read_text())["weight_map"]
    target = FOLDER / "nf4"
    with contextlib.ExitStack() as stack:
        temp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=FOLDER)))
        shards = {}
        for filename in sorted(set(mapping.values())):
            if filename not in LOCK["files"] or not filename.endswith(".safetensors"):
                raise ValueError(filename)
            f = stack.enter_context(safe_open(FOLDER / filename, framework="pt", device="cpu"))
            assert set(f.keys()) == {key for key, name in mapping.items() if name == filename}
            shards[filename] = f
        parts, references = [], {}
        total = 0
        tables = None
        for index in range(30):
            names = [name for name in mapping if name.startswith(f"model.layers.{index}.")]
            if index == 28:
                names = ["model.embed_tokens.weight", "model.norm.weight"]
            if index == 29:
                names = ["lm_head.weight"]
            assert len(names) == (12 if index < 28 else 30 - index)
            tensors = {}
            count = 0
            for name in sorted(names):
                value = shards[mapping[name]].get_tensor(name)
                assert value.dtype == torch.bfloat16
                count += value.numel()
                if value.ndim == 1 or index >= 28:
                    tensors[name] = value
                    continue
                assert value.numel() % 16384 == 0 and name.endswith("_proj.weight")
                q, state = bnb.functional.quantize_nf4(value.cuda().float(), blocksize=64, compress_statistics=True)
                assert state.nested and state.state2.blocksize == 256 and state.state2.dtype == torch.float32
                assert state.absmax.dtype == torch.uint8 and torch.isfinite(state.offset)
                codes = torch.cat((state.code, state.state2.code)).cpu()
                if tables is None:
                    tables = codes
                assert torch.equal(tables, codes) and codes.numel() == 272
                tensors[name] = torch.cat([raw(t) for t in (state.offset, state.state2.absmax, state.absmax, q)])
                decoded = bnb.functional.dequantize_nf4(q, quant_state=state)
                references[name] = hashlib.sha256(decoded.cpu().numpy()).hexdigest()
            total += count
            tensors["synapse.nf4.v1"] = tables
            path = temp / f"{index}.safetensors"
            save_file(tensors, path)
            parts.append(dict(size=path.stat().st_size, elements=count, sha256=sha(path)))
            print(index, parts[-1], flush=True)
        assert len(references) == 196 and total == 7615616512
        manifest = temp / "parts.json"
        manifest.write_text(json.dumps(parts, separators=(",", ":")) + "\n")
        meta = dict(parts_sha256=sha(manifest), parts=parts, source=LOCK["revision"],
                    parameters=total, projections=len(references), torch=torch.__version__, bnb=bnb.__version__,
                    decoded=references)
        if PIN.exists() and meta != json.loads(PIN.read_text()):
            raise ValueError("Unexpected conversion result")
        (temp / "conversion.json").write_text(json.dumps(meta, indent=2) + "\n")
        print("Index", meta["parts_sha256"], "bytes", sum(p["size"] for p in parts), flush=True)
        if target.exists():
            for path in temp.iterdir():
                if sha(path) != sha(target / path.name):
                    raise ValueError(f"Refusing to overwrite {path.name}")
        else:
            temp.rename(target)


if __name__ == "__main__":
    main()
