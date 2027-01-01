"""Verify and run locally produced archives from a new path containing spaces."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = (ROOT / 'VERSION').read_text().strip()


def require(value, message):
    if not value:
        raise ValueError(message)


def check(folder):
    expected = {}
    for line in (folder / 'SHA256SUMS').read_text().splitlines():
        sha, name = line.split('  ', 1)
        require(name not in expected, name)
        expected[name] = sha
    found = {p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
             for p in folder.rglob('*') if p.is_file() and p != folder / 'SHA256SUMS'}
    require(expected == found, f'Checksum or content mismatch in {folder}')


def run(folder, *cmd):
    print(folder.name, *cmd, flush=True)
    subprocess.run(cmd, cwd=folder, check=True, timeout=180, stdin=subprocess.DEVNULL)


def demo(folder, *cmd):
    log = subprocess.check_output(cmd, cwd=folder, timeout=180, stdin=subprocess.DEVNULL, text=True)
    require('"step":104' in log and '(int t) { return t + 1; }' in log, 'Unexpected demo output')
    print('PASS 104 steps and expected continuation', folder.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('assets', type=Path)
    parser.add_argument('--cuda', action='store_true')
    parser.add_argument('--windows', action='store_true', help='Run Windows CPU archive from a WSL checkout on a Windows drive')
    args = parser.parse_args()
    check(args.assets)
    (ROOT / 'build').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='archive test ', dir=ROOT / 'build') as d:
        path = Path(d)
        targets = {}
        for target in ('source', 'linux-x64', 'cuda-sm120', 'windows-x64'):
            name = 'Synapse-' + VERSION + '-' + target
            if target == 'windows-x64':
                with zipfile.ZipFile(args.assets / (name+'.zip')) as z:
                    require(all(p.startswith(name + '/') and '..' not in Path(p).parts for p in z.namelist()), 'unexpected ZIP path')
                    z.extractall(path)
            else:
                with tarfile.open(args.assets / (name+'.tar.gz')) as tar:
                    require(all(m.isfile() and m.name.startswith(name+'/') for m in tar), 'unexpected TAR entry')
                    tar.extractall(path, filter='data')
            folder = targets[target] = path / name
            check(folder)
            for rel in ('LICENSE','NOTICE','CITATION.cff','VERSION','licenses/blood/LICENSE'):
                require((folder / rel).read_bytes() == (ROOT / rel).read_bytes(), rel)
        # Already published alpha archives predate the disclosure policy.
        if (targets['source'] / 'SECURITY.md').is_file():
            for folder in targets.values():
                require((folder / 'SECURITY.md').read_bytes() == (ROOT / 'SECURITY.md').read_bytes(),
                        f'Missing or inconsistent security policy in {folder}')
        run(targets['source'], 'python3', '-B', 'tests/public.py')
        run(targets['source'], 'python3', '-B', 'bench/results.py')
        demo(targets['linux-x64'], './demo.sh')
        if args.windows:
            demo(targets['windows-x64'], 'cmd.exe', '/d', '/c', 'demo.cmd --no-pause')
            def state(key):
                files = list(targets[key].glob('runs/*/second/state.safetensors'))
                require(len(files) == 1, 'Expected one checkpoint')
                return files[0].read_bytes()
            require(state('windows-x64') == state('linux-x64'), 'Cross-platform checkpoint mismatch')
        if args.cuda:
            demo(targets['cuda-sm120'], 'bash', 'scripts/demo.sh', 'cuda')
    print('PASS archive contents, checksums and selected runtime tests')


if __name__ == '__main__':
    main()
