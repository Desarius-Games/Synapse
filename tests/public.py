"""Public smoke checks that require only Python, without network or GPU access."""
from pathlib import Path
import copy
import importlib.util
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
README = 'README.public.md' if (ROOT / 'README.public.md').is_file() else 'README.md'
spec = importlib.util.spec_from_file_location('synapse_results', ROOT / 'bench/results.py')
results = importlib.util.module_from_spec(spec)
spec.loader.exec_module(results)


class PublicTests(unittest.TestCase):
    def test_package_versions(self):
        version = (ROOT / 'VERSION').read_text().strip()
        for manifest in ('package.blood', 'cuda/package.blood'):
            declared = re.findall(r'^\s*version:\s*"([^"]+)"', (ROOT / manifest).read_text(), re.M)
            self.assertEqual(declared, [version], manifest)

    def test_links_and_identity(self):
        for name in (README,'BENCHMARKS.md','RELEASE.md','RESULTS.md'):
            text = (ROOT / name).read_text()
            self.assertIn('Dario Visaggio', text)
            self.assertIn((ROOT / 'VERSION').read_text().strip(), text)
            for url in re.findall(r'\]\(([^)]+)\)',text):
                if not url.startswith('https://'):
                    self.assertTrue((ROOT / url).exists(), url)
        self.assertIn('Desarius Games S.r.l.', (ROOT / 'NOTICE').read_text())
        self.assertIn('version: ' + (ROOT / 'VERSION').read_text().strip(), (ROOT / 'CITATION.cff').read_text())

    def test_readme_downloads(self):
        version = (ROOT / 'VERSION').read_text().strip()
        readme = (ROOT / README).read_text()
        self.assertEqual(readme.splitlines()[0], '# Synapse')
        self.assertIn('title: Synapse', (ROOT / 'CITATION.cff').read_text().splitlines())
        self.assertEqual((ROOT / 'NOTICE').read_text().splitlines()[0], 'Synapse')
        base = f'https://github.com/Desarius-Games/Synapse/releases/download/v{version}/'
        for suffix in ('windows-x64.zip', 'linux-x64.tar.gz', 'cuda-sm120.tar.gz'):
            self.assertIn(f'({base}Synapse-{version}-{suffix})', readme)
        self.assertIn(f'({base}SHA256SUMS)', readme)

    def test_elapsed_time_tables(self):
        def table_rows(filename):
            return [line.replace('**', '') for line in (ROOT / filename).read_text().splitlines()
                    if line.startswith(('| GPU ·', '| CPU ·'))]

        rows = []
        for folder in (ROOT / 'bench/results', ROOT / 'bench/results/reproduction'):
            for workload, reference, label in [
                ('B06', 'hf-peft', 'GPU · Qwen 0.5B LoRA, 20 training steps'),
                ('B11', 'hf', 'GPU · Qwen 7B, 24 replies of 16 tokens'),
                ('B03', 'torch-eager', 'CPU · Tiny GPT, 20 steps vs eager'),
                ('B03', 'torch-compile', 'CPU · Tiny GPT, 20 steps vs `torch.compile`'),
            ]:
                data = results.read(folder / (workload + '.json'))
                self.assertEqual(len(data['runs'][0]['ns']), 24 if workload == 'B11' else 20)
                totals = results.median_times_ns(data)
                baseline, native = totals[reference], totals['synapse']
                change = (native - baseline) * 100 / baseline
                effect = 'less' if change < 0 else 'more'
                times = [f'{t/1e6:.1f} ms' if workload == 'B03' else f'{t/1e9:.2f} s'
                         for t in (baseline, native)]
                rows.append(f'| {label} | {times[0]} | {times[1]} | {abs(change):.0f}% {effect} |')
        self.assertEqual(table_rows(README), rows[:4])
        self.assertEqual(table_rows('RESULTS.md'), rows)

    def test_readme_gpu_percentages(self):
        section = (ROOT / README).read_text().split('## Synapse vs PyTorch\n', 1)[1]
        summary = section.split('![', 1)[0]
        folders = (ROOT / 'bench/results', ROOT / 'bench/results/reproduction')
        expected = []
        for workload, reference in [('B06', 'hf-peft'), ('B11', 'hf')]:
            for folder in folders:
                ratio = results.read(folder / (workload + '.json'))['ratios'][reference]
                expected.append(f'{(ratio - 1) * 100:.1f}%')
        self.assertEqual(re.findall(r'\d+(?:\.\d+)?%', summary), expected)

    def test_bad_samples(self):
        data = results.read(ROOT / 'bench/results/B11.json')
        for field,value in [('parity', False), ('ns', [0]*24), ('tokens', [15]*24), ('responses', ['abc']*24)]:
            bad = copy.deepcopy(data)
            bad['runs'][1][field] = value
            with self.assertRaises(ValueError):
                results.verify(bad)
        data['parity']['outside'] = 1
        with self.assertRaises(ValueError):
            results.verify(data)

    def test_bad_ratio_and_missing_pair(self):
        for workload in ['B03', 'B06']:
            data = results.read(ROOT / f'bench/results/{workload}.json')
            bad = copy.deepcopy(data)
            bad['ratios'][next(iter(bad['ratios']))] = 100
            with self.assertRaises(ValueError):
                results.verify(bad)
            data['runs'].pop()
            with self.assertRaises(ValueError):
                results.verify(data)

    def test_missing_model_never_triggers_download(self):
        with tempfile.TemporaryDirectory() as work:
            for profile in ('lora','qlora','7b'):
                r = subprocess.run(['bash','scripts/demo.sh',profile], cwd=ROOT, timeout=5,
                                   env={'PATH':'/usr/bin:/bin','SYNAPSE_HOME':work},
                                   capture_output=True, text=True)
                self.assertNotEqual(r.returncode,0)
                self.assertIn('prepare.sh '+profile+' --download',r.stderr)
            self.assertEqual(list(Path(work).iterdir()), [])

    def test_scripts_parse(self):
        for name in (ROOT / 'release-files.txt').read_text().splitlines():
            if name.endswith('.sh'):
                subprocess.run(['bash','-n',name], cwd=ROOT, check=True)


if __name__ == '__main__':
    unittest.main()
