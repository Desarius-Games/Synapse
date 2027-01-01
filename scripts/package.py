"""Build a clean source tree and deterministic release archives, with no network access."""
import argparse
import gzip
import hashlib
import io
from pathlib import Path
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
README = 'README.public.md' if (ROOT / 'README.public.md').is_file() else 'README.md'
VERSION = (ROOT / 'VERSION').read_text().strip()
NAME = 'Synapse-' + VERSION
NOTICES = ['LICENSE', 'NOTICE', 'VERSION', 'CITATION.cff', 'RELEASE.md', 'SECURITY.md',
           'licenses/blood/LICENSE', 'licenses/blood/THIRD-PARTY-NOTICES.md', 'licenses/blood/UNICODE-LICENSE.txt']


def sha(b):
    return hashlib.sha256(b).hexdigest()


def checksums(files):
    return ''.join(f'{sha(data)}  {name}\n' for name, data in sorted(files.items())).encode()


def source_files():
    files = {}
    for name in (ROOT / 'release-files.txt').read_text().splitlines():
        p = ROOT / (README if name == 'README.md' else name)
        if not name or name in files or p.resolve() != p or not p.is_relative_to(ROOT) or not p.is_file():
            raise ValueError(f'Unsafe, missing or duplicate source entry {name!r}')
        if ('..' in p.parts or set(Path(name).parts) & {'runs','evidence','dist','build','.tools','.git','.synapse','__pycache__'}
                or name.endswith(('.safetensors', '.log', '.pem', '.bin', '.key', '.pyc')) or p.stat().st_size > 2**20):
            raise ValueError(f'Unexpected asset {name}')
        data = p.read_bytes()
        data.decode('utf-8')
        if name == 'README.md' and not data.startswith(b'# Synapse\n'):
            raise ValueError('Expected the Synapse public README')
        if re.search(rb'/(?:mnt/[a-z]|home)/[a-zA-Z0-9._-]+/', data) or b'BEGIN ' + b'PRIVATE KEY' in data:
            raise ValueError(f'Local content in {name}')
        if name.endswith(('.cmd','.ps1')):
            data = data.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
        files[name] = data
    if 'README.md' not in files or 'README.public.md' in files:
        raise ValueError('Export the public README only as README.md')
    return files


def mode(name):
    return 0o755 if name.endswith('.sh') or name in ('synapse','build/synapse-cuda-session') else 0o644


def pack(out, target, files):
    name = f'{NAME}-{target}'
    entries = dict(files)
    entries['SHA256SUMS'] = checksums(files)
    if target == 'windows-x64':
        path = out / (name + '.zip')
        with zipfile.ZipFile(path, 'x') as archive:
            for rel, data in sorted(entries.items()):
                entry = zipfile.ZipInfo(name + '/' + rel)
                entry.external_attr = (stat.S_IFREG | mode(rel)) << 16
                archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)
    else:
        path = out / (name + '.tar.gz')
        with path.open('xb') as f, gzip.GzipFile(filename='', mode='wb', fileobj=f, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode='w', format=tarfile.GNU_FORMAT) as archive:
                for rel, data in sorted(entries.items()):
                    entry = tarfile.TarInfo(name + '/' + rel)
                    entry.mode, entry.size = mode(rel), len(data)
                    archive.addfile(entry, io.BytesIO(data))
    return path


def binaries(files, folder):
    common = {name:files[name] for name in NOTICES}
    def binary(name):
        p = folder / name
        if p.is_symlink() or not p.is_file():
            raise ValueError(f'Missing binary {p}')
        return p.read_bytes()
    yield 'linux-x64', {**common, 'demo.sh':files['examples/demo.sh'], 'step.c':files['examples/step.c'],
                        **{name:binary(name) for name in ('synapse','synapse.h','libsynapse.so')}}
    yield 'windows-x64', {**common, 'demo.cmd':files['examples/demo.cmd'], 'synapse.exe':binary('synapse.exe')}
    gpu = {**common, 'build/synapse-cuda-session':binary('synapse-cuda-session')}
    for name in ('scripts/checkpoint.sh','scripts/demo.sh','fixtures/game-code.jsonl',
                 'fixtures/game-static.jsonl','fixtures/qwen05-batches.json'):
        gpu[name] = files[name]
    yield 'cuda-sm120', gpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bin-dir', type=Path, help='include Linux, Windows and CUDA executables built from this version')
    parser.add_argument('--out', type=Path, default=ROOT / 'dist' / ('v' + VERSION))
    args = parser.parse_args()
    if not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+(?:-[a-zA-Z0-9.]+)?', VERSION):
        raise ValueError('Invalid VERSION')
    dest = args.out.resolve()
    if dest.exists():
        parser.error('Choose a new --out directory to preserve previous releases')
    files = source_files()
    if sha(b'\n' + files['LICENSE'].lstrip(b'\n')) != 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30':
        raise ValueError('Unexpected Apache license text')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / 'staging'
        repo, assets = stage / 'repository', stage / 'assets'
        assets.mkdir(parents=True)
        for name, data in files.items():
            path = repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            path.chmod(mode(name))
        subprocess.run([sys.executable, '-B', 'bench/results.py'], cwd=repo, check=True)
        archives = [pack(assets, 'source', files)]
        if args.bin_dir:
            for target, entries in binaries(files, args.bin_dir):
                archives.append(pack(assets, target, entries))
        (assets / 'SHA256SUMS').write_bytes(checksums({p.name:p.read_bytes() for p in archives}))
        stage.rename(dest)
    print(f'{len(files)} source files, {len(archives)} archives in {dest}')


if __name__ == '__main__':
    main()
