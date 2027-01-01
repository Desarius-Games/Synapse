"""Export only numeric samples and provenance, and recalculate published ratios offline."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
NAMES = ('B03', 'B06', 'B11')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def median_times_ns(data):
    """Sum the timed steps/requests in each process before taking its engine's median."""
    totals = {}
    for run in data['runs']:
        totals.setdefault(run['engine'], []).append(sum(run['ns']))
    return {engine: median(values) for engine, values in totals.items()}


def export(name, folder):
    """Select fields explicitly. Keep machine names, prompts and run paths private."""
    spec = ROOT / 'workloads' / (name + '.json')
    cfg = read(spec)
    runs = []
    data = dict(workload=name, spec_sha256=digest(spec), runs=runs)
    if name == 'B11':
        summary = read(folder / 'summary.json')
        protocol = read(folder / 'protocol.json')
        parity = read(folder / 'parity.json')
        require(summary['parity'] == summary['execution'] == 'PASS', 'incomplete comparison')
        require(all(cfg[k] == protocol[k] for k in ('ids', 'prompts', 'pairs', 'warmup', 'measured', 'atol', 'rtol',
                    'context', 'max_new_tokens', 'batch', 'greedy', 'seed', 'tf32')), 'B11 protocol differs')
        require(parity['protocol'] == digest(folder / 'protocol.json') == summary['protocol_sha256'], 'protocol changed')
        data.update(binary_sha256=protocol['hashes'][protocol['binary']],
                    adapter_sha256=protocol['hashes'][protocol['model'] + '/adapter/adapter_model.safetensors'],
                    versions=read(folder / 'checked-versions.json'),
                    parity={key:parity[key] for key in ('total','outside','max_abs','negative_control','finite','identical_responses')})
        for rep, pair in enumerate(cfg['pairs']):
            for engine in pair:
                record = read(folder / f'{rep+1}-{engine}.json')
                require(record['passed'] and record['protocol'] == parity['protocol'], 'unverified response')
                samples = record['measured']
                require([s['index'] for s in samples] == cfg['measured'], 'prompt order')
                runs.append(dict(engine=engine, pair=rep+1, parity=True, ns=[s['ns'] for s in samples],
                                 tokens=[s['tokens'] for s in samples], responses=[s['response_sha256'] for s in samples]))
        data['ratios'] = {'hf':round(summary['median_ratio'], 3)}
    else:
        env = read(folder / 'environment.json')
        report = read(folder / 'report.json')
        require(env['suite'] == 'local' and env['workload'] == cfg, 'unexpected training workload')
        data.update(binary_sha256=env['executable'], runner_sha256=env['runner'])
        warm, count, _ = cfg['suite']['local']
        for row in report['records']:
            run = folder / (row['engine'] + '-' + str(row['rep']))
            check = read(run / 'parity.json')
            require(row['parity'] and check['ok'] and not check['failures'], 'failed numerical gate')
            samples = [json.loads(s) for s in (run / 'samples.jsonl').read_text().splitlines()][warm:]
            ns = [s['ns'] for s in samples]
            tokens = [s['targets'] for s in samples]
            require(len(ns) == count and sum(ns) == row['ns'] and sum(tokens) == row['targets'], 'wrong totals')
            runs.append(dict(engine=row['engine'], pair=row['rep']+1, parity=True, ns=ns, tokens=tokens))
        data['ratios'] = {s['engine']:s['ratio'] for s in report['summary'] if s['engine'] != 'synapse'}
    return data


def verify(data):
    name = data['workload']
    require(name in NAMES, 'unknown workload')
    spec = ROOT / 'workloads' / (name+'.json')
    require(data['spec_sha256'] == digest(spec), 'workload file changed')
    cfg = read(spec)
    if name == 'B11':
        pairs = cfg['pairs']
        count = len(cfg['measured'])
        p = data['parity']
        require(p['finite'] and p['negative_control'] and p['outside'] == 0 and
                p['identical_responses'] == len(cfg['ids']) and
                p['total'] == len(cfg['ids'])*cfg['max_new_tokens']*cfg['expected_vocabulary'], 'logit parity')
    else:
        _, count, repeats = cfg['suite']['local']
        # B06 records are emitted after each parity check in canonical engine order.
        # B03 records are emitted immediately and follow the execution order.
        pairs = [cfg['engines'][::1 if name == 'B06' or i%2 == 0 else -1] for i in range(repeats)]
    expected = [(i+1, e) for i,pair in enumerate(pairs) for e in pair]
    require([(r['pair'],r['engine']) for r in data['runs']] == expected, 'missing or reordered run')
    rates = {e:[] for e in pairs[0]}
    for r in data['runs']:
        require(r['parity'] and len(r['tokens']) == len(r['ns']) == count, 'missing measurements')
        require(all(type(s) is int and s > 0 for s in r['tokens']+r['ns']), 'invalid sample')
        require(r['tokens'] == data['runs'][0]['tokens'], 'different workload')
        if name == 'B11':
            require(r['tokens'] == [cfg['max_new_tokens']]*count and len(r['responses']) == count and
                    r['responses'] == data['runs'][0]['responses'], 'different generation')
        rates[r['engine']].append(sum(r['tokens'])*1e9/sum(r['ns']))
    ratios = {e:round(median(a/b for a,b in zip(rates['synapse'], values, strict=True)), 3)
              for e,values in rates.items() if e != 'synapse'}
    require(ratios == data['ratios'], 'paired ratios differ')
    print(name, 'median total seconds', {e:round(ns/1e9,6) for e,ns in median_times_ns(data).items()})
    print(name, 'median rates', {e:round(median(x),2) for e,x in rates.items()}, 'paired ratios', ratios)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', choices=NAMES)
    parser.add_argument('--from-run', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.export and args.from_run and args.out:
        data = export(args.export, args.from_run)
        verify(data)
        with args.out.open('x') as out:
            print(json.dumps(data, indent=2, allow_nan=False), file=out)
    elif any(vars(args).values()):
        parser.error('specify --export, --from-run and --out together')
    else:
        for folder in (ROOT / 'results', ROOT / 'results/reproduction'):
            print('Checking', folder.relative_to(ROOT))
            expected = {}
            for name in NAMES:
                path = folder / (name+'.json')
                data = read(path)
                require(data['workload'] == name, 'wrong file')
                verify(data)
                expected[path.name] = digest(path)
            manifest = (folder / 'SHA256SUMS').read_text()
            require(manifest == ''.join(f'{v}  {k}\n' for k,v in expected.items()), 'sample digests differ')
