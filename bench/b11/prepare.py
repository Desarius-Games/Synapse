"""Freeze this local build and a new FP32 adapter against the published B11 inputs."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

assert __debug__
out = Path(__file__).parent
native = 'build/synapse-cuda-session'
model = Path(sys.argv[1]).parent
base = Path(os.environ['SYNAPSE_HOME']) / 'qwen7'


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def record(name, data):
    with (out / name).open('x') as f:
        print(json.dumps(data, indent=2, allow_nan=False), file=f)


def capture(*args, **kw):
    return subprocess.check_output(args, text=True, **kw).strip()


cfg = read('bench/workloads/B11.json')
trial = read('configs/qwen7-trial.json')
manifest = json.loads((model / 'latest').read_text().splitlines()[0])
assert manifest['big'] and manifest['nf4'] and not manifest['bf16']
assert manifest['context'] == cfg['context'] == 128
assert manifest['model']['seed'] == cfg['seed'] and manifest['model']['step'] == 4
assert sha(model / 'batches.json') == trial['batches']
assert sha(base / 'nf4/parts.json') == trial['manifest'] == manifest['model']['base_hash']
assert sha(base / 'tokenizer.json') == read('configs/qwen7-source.json')['files']['tokenizer.json']['sha256']
cases = [json.loads(row) for row in Path('fixtures/game-static.jsonl').read_text().splitlines()]
assert [r['prompt'] for r in cases if r['split'] == 'test'] == cfg['prompts']
# The native tokenizer diagnostic reads qwen05. Use only a temporary copy of the
# 7B tokenizer, already pinned to the same digest, even on a 7B-only installation.
with tempfile.TemporaryDirectory() as work:
    folder = Path(work) / 'qwen05'
    folder.mkdir()
    shutil.copyfile(base / 'tokenizer.json', folder / 'tokenizer.json')
    for prompt, expected in zip(cfg['prompts'], cfg['ids'], strict=True):
        encoded = capture(native, 'chat-tokens', '--prompt', prompt, env=dict(os.environ, SYNAPSE_HOME=work))
        assert json.loads(encoded)['tokens'] == expected
        assert len(expected) + cfg['max_new_tokens'] <= cfg['context']
limits = read('configs/qwen05-v1.json')['strict_parity']
assert cfg['atol'] == limits['logits_atol'] and cfg['rtol'] == limits['logits_rtol']
inputs = [native, model / 'latest', model / 'batches.json', model / 'adapter/adapter_model.safetensors',
          model / 'adapter/adapter_config.json', model / 'adapter/synapse_base.json',
          'configs/qwen05-v1.json', 'configs/qwen7-trial.json', 'configs/qwen7-source.json',
          'fixtures/game-code.jsonl', 'fixtures/game-static.jsonl', 'bench/b11/qwen7_fp32.py',
          'bench/workloads/B11.json', 'scripts/checkpoint.sh', 'scripts/build.sh', 'package.lock',
          'cuda/package.blood', *sorted(Path('src').glob('*.blood')),
          *sorted(Path('cuda/src').glob('*.blood')), *sorted(Path('kernels').glob('*.cu*'))]
gpu = capture('nvidia-smi', '--query-gpu=name', '--format=csv,noheader')
assert len(gpu.splitlines()) == 1
cfg.update(device=gpu, binary=native, model=str(model), hashes={str(f): sha(f) for f in inputs})
record('protocol.json', cfg)
toolkit = Path(os.environ.get('CUDA_HOME', '/usr/local/cuda-12.8'))
record('machine.json', dict(kernel=platform.platform(), cpu=capture('lscpu'), gpu=capture('nvidia-smi'),
       compiler=capture(toolkit / 'bin/nvcc', '--version'), native_libs=capture('ldd', native)))
