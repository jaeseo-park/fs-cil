"""Re-aggregate the supplied MoE report archive, Python 3.9+, standard library.
Run without arguments to check record/. Optionally pass the original .tar.gz.
Read-only. No extraction, model loading, execution of archive code, or GPU.
The checks below verify consistency of recorded numbers, not model fidelity.
"""
import argparse
import hashlib
import json
import math
import re
import tarfile
from pathlib import Path, PurePosixPath
from statistics import mean, median, stdev

DOMAINS = ('prose', 'code', 'cross')
CAPS = (15, 20, 25, 35)
S = ['base_s%d' % n for n in range(5)]
F = ['f1_b1_L17_fl'] + ['fs_s%d' % n for n in range(1, 5)]
B = ['base_big_s%d' % n for n in range(3)]
G = ['fs_big_s%d' % n for n in range(3)]
ROOT = Path(__file__).resolve().parent
FROZEN = "02f9c2eff81c1aeeb1f6d2b7e7d57a4498974f9ccbb65bce2407b3260129f67d"


def check(ok, what):
    if not ok:
        raise ValueError(what)


def read_bundle(path):
    keep = re.compile(r'(eval_frozen\.py|logs/eval_frozen\.sha256|'
                      r'runs/[^/]+/(eval\.json|train_log\.txt)|'
                      r'runs/(offload_bench|switch_cost_big)\.jsonl|'
                      r'checkpoints_final/(index\.json|[^/]+/(model_card|eval)\.json))')
    files = {}
    if path is None:
        archive_dir = ROOT / 'record'
        for item in archive_dir.rglob('*'):
            name = item.relative_to(archive_dir).as_posix()
            if item.is_file() and keep.fullmatch(name):
                files[name] = item.read_bytes()
        return files
    with tarfile.open(path, 'r:*') as archive:
        for item in archive:
            name = str(PurePosixPath(item.name)).removeprefix('moe_cache_research/')
            if item.isfile() and keep.fullmatch(name):
                check(name not in files and item.size <= 2**21 and len(files) < 1000, name)
                files[name] = archive.extractfile(item).read()
    return files


def verify(files):
    sha = hashlib.sha256(files['eval_frozen.py']).hexdigest()
    check(sha == FROZEN, 'historical evaluator')
    check(files['logs/eval_frozen.sha256'].decode().split()[0] == sha, 'file hash')
    runs = {name.split('/')[1]: json.loads(data) for name, data in files.items()
            if name.startswith('runs/') and name.endswith('/eval.json')}
    check(len(runs) == 48, 'expected the original 48 eval records')
    for name, run in runs.items():
        cfg, meta = run['config'], run['meta']
        args = meta['args']
        check(name == args['name'] and PurePosixPath(run['ckpt']).parent.name == name, name)
        check(run['eval_frozen_sha256'] == sha, name + ' evaluator')
        check(run['data_sha256'] == runs[S[0]]['data_sha256'] and len(run['data_sha256']) == 4, name + ' hashes')
        check((cfg['n_experts'], cfg['top_k']) == (32, 2), name + ' top-k')
        check(meta['tokens'] == meta['steps'] * args['bs'] * args['accum'] * cfg['seq_len'], name + ' tokens')
        check(run['dead_experts'] == sum(run['per_layer_dead']), name + ' dead')
        log = files['runs/' + name + '/train_log.txt'].decode()
        check(json.loads(log.splitlines()[0].split(' | ')[1]) == args, name + ' arguments')
        header = '[eval_frozen] prose ppl %.3f | code ppl %.3f | cross ppl %.3f' % tuple(
            run[d]['val_ppl'] for d in DOMAINS)
        miss = '/'.join('%.4f' % run['cross']['miss@%d' % c] for c in CAPS)
        check(log.count(header) == 1 and miss in log, name + ' eval log')
        for d, ntok in zip(DOMAINS, (2**21, 2**21, 2**20)):
            q = run[d]
            check(q['n_tokens'] == ntok, name + ' eval size')
            check(math.isclose(math.exp(q['val_loss']), q['val_ppl'], rel_tol=1e-11), name + ' PPL')
            for c, count in zip(CAPS, (5, 6, 8, 11)):
                key = 'miss@%d' % c
                layers = q['per_layer'][key]
                check(len(layers) == cfg['n_layers'] and all(0 <= x <= 1 for x in layers), name + ' layers')
                check(q['slots@%d' % c] == count and abs(mean(layers)-q[key]) < 1e-9, name + ' miss')
        for c in (20, 25):
            v = mean(run[d]['miss@%d' % c] for d in DOMAINS)
            check(abs(v - run['avg_miss@%d' % c]) < 1e-10, name + ' average')
        mix = run['cross']
        # Shifted targets: 341 prose incl. separator, 342 code incl. separator, 341 prose.
        pooled = (682*math.log(mix['prose_seg_ppl']) + 342*math.log(mix['code_seg_ppl']))/1024
        check(abs(pooled-mix['val_loss']) < 1e-6, name + ' cross NLL')
        for c in CAPS:
            k = 'miss@%d' % c
            weighted = (mix[k+'_after_switch64'] + 7*mix[k+'_steady'])/8
            check(abs(weighted-mix[k]) < 1e-6, name + ' switch ratios')
    cards = json.loads(files['checkpoints_final/index.json'])
    check(len(cards) == len({x['label'] for x in cards}) == 9, 'model card count')
    for card in cards:
        root = 'checkpoints_final/' + card['label'] + '/'
        src = runs[card['source_run']]
        check(json.loads(files[root+'eval.json']) == src, root + 'eval')
        check(json.loads(files[root+'model_card.json']) == card, root + 'card')
        check(all(card[d+'_ppl'] == src[d]['val_ppl'] for d in DOMAINS), root + 'card PPL')
        check(card['config'] == src['config'] and card['eval_frozen_sha256'] == sha, root + 'card config')
    print('Consistent eval records:', len(runs), 'matching export cards:', len(cards))
    print('Evaluator SHA256:', sha)
    print('Data hashes agree across runs. Data bytes and model weights were not verified.')
    return runs


def value(run, key):
    for part in key.split('.'):
        run = run[part]
    return run


def compare(runs, base, method, title, detail=True):
    check(len(base) == len(method), 'unpaired groups')
    def avg(group, k):
        return mean(value(runs[n], k) for n in group)
    def delta(a, b, k):
        return 100 * (avg(b, k) / avg(a, k) - 1)
    fields = ['prose.val_ppl', 'code.val_ppl', 'cross.code_seg_ppl',
              'avg_miss@20', 'avg_miss@25', 'cross.miss@20', 'cross.miss@25']
    print('\n' + title + '    relative changes (%)')
    print('              prose    code   mixCode  avgM20  avgM25   mixM20  mixM25')
    passed = 0
    for b, m in zip(base, method):
        x, y = runs[b], runs[m]
        for k in ['config', 'n_params_total', 'n_params_active', 'meta.tokens', 'meta.steps'] + [
                'meta.args.'+s for s in 'seed data_seed lb zloss lr wd warmup cf bs accum'.split()]:
            check(value(x, k) == value(y, k), m + ' vs ' + b + ' ' + k)
        v = [delta([b], [m], k) for k in fields]
        ok = max(v[:2]) <= 1 and max(v[3:5]) <= -30 and y['dead_experts'] == 0
        passed += int(ok)
        print('seed %-6d' % y['meta']['args']['seed'], ''.join('%+8.3f' % i for i in v), 'pass' if ok else 'fail')
    print('mean ratio ', ''.join('%+8.3f' % delta(base, method, k) for k in fields), 'paired %s/%s' % (passed, len(method)))
    if not detail:
        print('vs 5 baseline seeds: prose %+.3f%%, code %+.3f%%' %
              (delta(S, method, fields[0]), delta(S, method, fields[1])))
        return
    for k in ['cross.switch_rate', 'cross.unique_per_128win', 'cross.unique_per_seq',
              'cross.miss@15', 'cross.miss@35', 'load_entropy_norm', 'dead_experts']:
        print('%s  %.5f -> %.5f' % (k, avg(base, k), avg(method, k)))
    for k in ('prose.val_loss', 'code.val_loss'):
        v = [value(runs[m], k)-value(runs[b], k) for b, m in zip(base, method)]
        t95 = {3: 2.919985580, 5: 2.131846786}[len(v)]
        bound = mean(v) + t95 * stdev(v) / math.sqrt(len(v))
        print(k, 'exploratory one-sided paired t 95%% upper PPL bound %+.3f%%' % (100*math.expm1(bound)))
    print('Code leave-one-pair-out, by omitted seed:', [
        round(delta(base[:i]+base[i+1:], method[:i]+method[i+1:], fields[1]), 3) for i in range(len(base))])


def timing(files, base, method):
    def speed(n, fix):
        log = files['runs/'+n+'/train_log.txt'].decode()
        rows = re.findall(r'^step (\d+)/(\d+) .* tok/s (\d+)K', log, re.M)
        v = [float(t) for i, total, t in rows if int(i) >= .35 * int(total)]
        last = int(rows[-1][0]) - int(rows[-2][0])
        if fix:
            period = json.loads(files['runs/'+n+'/eval.json'])['meta']['args']['log_every']
            v[-1] *= last / period
        return median(v)
    for fix in [False, True]:
        b = median(speed(n, fix) for n in base)
        print('Median-based step overhead %s: %+.3f%%' %
              ('corrected' if fix else 'logged', mean(100*(b/speed(n, fix)-1) for n in method)))


def probes(files):
    rows = [json.loads(s) for s in files['runs/switch_cost_big.jsonl'].splitlines()]
    d = {r['run']: r for r in rows}
    check(len(d) == len(rows) == 6, 'switch probe')
    for seg in ('first_switch_segment', 'second_switch_segment'):
        bins = ['0-16', '16-64', '64-128', '128-341']
        diff = [mean(d[y][seg][k]-d[x][seg][k] for x, y in zip(B, G)) for k in bins]
        print('\n' + seg, 'PPL changes (%) on 512 sequences')
        print(dict(zip(bins, [round(100*math.expm1(v), 3) for v in diff])))
        w = [v*n for v, n in zip(diff, [16, 48, 64, 213])]
        print('first 16 share of excess NLL: %.2f%%, remaining 325 PPL change: %+.3f%%' %
              (100*w[0]/sum(w), 100*math.expm1(sum(w[1:])/325)))
    rows = [json.loads(s) for s in files['runs/offload_bench.jsonl'].splitlines()]
    off = {(PurePosixPath(r['ckpt']).parent.name, r['ratio']): r for r in rows}
    check(len(off) == len(rows) == 8, 'replay probe')
    for c in (.2, .25):
        print('\nMoE-only replay, ratio', c)
        for k in ['MB_per_token', 'ms_per_token_moe']:
            a, b = (mean(off[n, c][k] for n in g[:2]) for g in (B, G))
            print('%s %.4f -> %.4f, ratio %.3fx' % (k.replace('MB_', 'MiB_'), a, b, a/b))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', nargs='?', help='Optional path to the original bundle')
    files = read_bundle(p.parse_args().archive)
    runs = verify(files)
    for base, method, title in [(S, F, '135M FS-CIL'), (B, G, '350M FS-CIL')]:
        compare(runs, base, method, title)
        timing(files, base, method)
    compare(runs, S[:3], ['fs_det_s%d' % i for i in range(3)], '135M detached', False)
    compare(runs, S[:3], ['hinge_b01_fl', 'hinge_b01_fl_s1', 'hinge_b01_fl_s2'], '135M full hinge', False)
    probes(files)


if __name__ == '__main__':
    main()
