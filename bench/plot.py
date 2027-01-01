"""Rebuild the accessible comparison chart from the two sets of paired results."""
from pathlib import Path
import json
import sys
import results

base = Path(__file__).parent / 'results'
rows = [
    ('B06', 'hf-peft', '0.5B LoRA training', 'GPU · Transformers + PEFT'),
    ('B11', 'hf', '7B generation', 'GPU · Transformers + PEFT'),
    ('B03', 'torch-eager', 'Tiny GPT', 'CPU · PyTorch eager'),
    ('B03', 'torch-compile', 'Tiny GPT', 'CPU · torch.compile'),
]
def load(folder):
    data = {}
    for key in results.NAMES:
        info = json.loads((folder / (key+'.json')).read_text())
        results.verify(info)
        data[key] = info['ratios']
    return data


def chart():
    first, second = load(base), load(base / 'reproduction')
    def pos(ratio):
        return 322+ratio*214
    parts = ['''<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="492" viewBox="0 0 1160 492" role="img" aria-labelledby="title description">
<title id="title">Synapse throughput relative to PyTorch</title>
<desc id="description">The two CPU tests favor PyTorch. The two short GPU tests favor Synapse. Each point is the median of three paired runs.</desc>
<rect width="1160" height="492" rx="20" fill="#102535"/>
<g font-family="Inter,Segoe UI,DejaVu Sans,sans-serif" fill="#f3f8fb">
<text x="34" y="46" font-weight="700" font-size="29">Synapse vs PyTorch · tokens per second</text>
<text x="34" y="78" fill="#c6d9e3" font-size="18">1× = PyTorch throughput. Above 1× favors Synapse. Median of three paired ratios per series.</text>
<g font-size="16" fill="#ccdee6" font-weight="600">
<text x="34" y="123">Workload</text>
<circle cx="866" cy="117" r="6" stroke="#fcd48d" stroke-width="3" fill="#102535"/>
<text x="881" y="123">Original</text>
<path d="M1013 109l8 8-8 8-8-8Z" fill="#4ae0c0"/>
<text x="1030" y="123">Rebuild</text></g>''']
    for tick in (0,0.5,1,1.5,2):
        x = pos(tick)
        color = '#b7cfdc' if tick == 1 else '#345267'
        parts.append(f'<path d="M{x} 141V428" stroke="{color}" stroke-width="1.5"/><text x="{x}" y="123" fill="#d2e0eb" text-anchor="middle" font-size="16">{tick}×</text>')
    for i,(work,engine,title,label) in enumerate(rows):
        y = 176 + i*72
        a,b = first[work][engine], second[work][engine]
        x,z = pos(a), pos(b)
        parts.append(f'''<path d="M32 {y-36}H1128" stroke="#2d475b"/>
<text x="34" y="{y-2}" font-size="21" font-weight="600">{title}</text>
<text x="34" y="{y+21}" font-size="16" fill="#b9cddd">{label}</text>
<path d="M322 {y}H810" stroke="#345267" stroke-width="2"/>
<path d="M{x:.3f} {y-6} L{z:.3f} {y+6}" stroke="#cbdae5" stroke-width="2"/>
<circle cx="{x:.3f}" cy="{y-6}" r="7" stroke-width="3" fill="#102535" stroke="#fcd48d"/>
<path d="M{z:.3f} {y-3}l9 9-9 9-9-9Z" fill="#4ae0c0"/>
<text x="906" y="{y+7}" font-size="22" font-weight="600" text-anchor="middle" fill="#fcd48d">{a:.3f}×</text>
<text x="1053" y="{y+7}" font-size="22" font-weight="600" text-anchor="middle" fill="#4ae0c0">{b:.3f}×</text>''')
    parts.append('''<path d="M32 428H1128" stroke="#345267"/>
<text x="34" y="465" font-size="16" fill="#b9cddd">Dario Visaggio · Synapse</text>
<text x="1127" y="465" font-size="16" fill="#b9cddd" text-anchor="end">Core Ultra 9 285K · RTX 5090 · single machine · short runs</text></g></svg>''')
    return '\n'.join(parts)+'\n'


if __name__ == '__main__':
    svg = base / 'comparison.svg'
    if sys.argv[1:] == ['--check']:
        if svg.read_text() != chart():
            raise SystemExit('Chart differs from the verified samples')
    else:
        svg.write_text(chart())
