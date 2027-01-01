"""Public smoke checks that require only Python, without network or GPU access."""
from pathlib import Path
import copy
import importlib.util
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('synapse_results', ROOT / 'bench/results.py')
results = importlib.util.module_from_spec(spec)
spec.loader.exec_module(results)


class PublicTests(unittest.TestCase):
    def test_links_and_identity(self):
        for name in ('README.md','BENCHMARKS.md','RELEASE.md','RESULTS.md'):
            text = (ROOT / name).read_text()
            self.assertIn('Dario Visaggio', text)
            self.assertIn((ROOT / 'VERSION').read_text().strip(), text)
            for url in re.findall(r'\]\(([^)]+)\)',text):
                if not url.startswith('https://'):
                    self.assertTrue((ROOT / url).exists(), url)
        self.assertIn('Desarius Games S.r.l.', (ROOT / 'NOTICE').read_text())
        self.assertIn('version: ' + (ROOT / 'VERSION').read_text().strip(), (ROOT / 'CITATION.cff').read_text())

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
