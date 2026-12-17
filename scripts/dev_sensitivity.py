"""Read-only sensitivity on sealed Dev score vectors. No model fitting or Test input."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

ARMS = ('T', 'TV-O', 'TV-M', 'TV-S')
CONTROLS = ('T', 'TV-M', 'TV-S')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def table(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sealed-dev', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root, out = args.sealed_dev.resolve(strict=True), args.output.resolve()
    if out.is_relative_to(root):
        parser.error('Write outside the sealed evidence tree.')
    evidence = read(root/'EVIDENCE_MANIFEST.json')
    assert evidence['decision'] == 'NO-GO' and evidence['evaluation_split'] == 'dev'
    seal = evidence['results']

    def verified(name):
        path = root/name
        assert path.stat().st_size == seal[name]['bytes'] and sha(path) == seal[name]['sha256'], name
        return path

    config = read(verified('GATE_B_CONFIG.yaml'))
    seeds = config['training']['seeds']
    receipt = read(verified('training/train_receipt.json'))
    results = read(verified('evaluation/gate_b_dev_metrics.json'))
    assert results['train_receipt_sha256'] == sha(root/'training/train_receipt.json')
    assert receipt['phase'] == 'train' and receipt['status'] == 'COMPLETE' and receipt['seeds'] == seeds
    with verified('evaluation/DEV_CANDIDATE_ORDER.csv').open(encoding='utf-8',newline='') as file:
        rows = list(csv.DictReader(file))
    topics = np.array([row['topic'] for row in rows])
    gold = np.array([int(row['gold']) for row in rows])
    assert all(int(r['index'])==i for i,r in enumerate(rows))
    pair_ids = [tuple(sorted((r['mention_a'], r['mention_b']))) for r in rows]
    assert len(set(pair_ids))==len(rows)
    pair_digest = hashlib.sha256()
    for pair,y in zip(pair_ids,gold,strict=True):
        pair_digest.update((json.dumps([*pair,int(y)],separators=(',',':'))+'\n').encode())
    assert pair_digest.hexdigest()==receipt['dev_pair_id_label_sha256']
    assert sorted(set(topics))==results['topics']
    assert gold.size==96099 and gold.sum()==5569 and len(np.unique(topics))==8
    scores = {(s,a):np.load(verified(f'training/{s}/{a}.npy'),allow_pickle=False) for s in seeds for a in ARMS}
    assert all(v.shape==gold.shape and np.isfinite(v).all() for v in scores.values())

    def ap_for(mask):
        if not 0 < gold[mask].sum() < mask.sum():
            return dict.fromkeys(scores, None)
        return {(s,a):float(average_precision_score(gold[mask],v[mask])) for (s,a),v in scores.items()}

    full = ap_for(np.ones(len(gold),dtype=bool))
    for row in results['results']:
        np.testing.assert_allclose(full[row['seed'],row['arm']],row['ap'],atol=1e-14,rtol=0)

    def contrasts(scores, retained, scope, excluded, n, positive):
        return [dict(scope=scope,subset=excluded,candidates=int(n),positives=int(positive),
                     retained_seed_count=len(retained),comparison=f'TV-O minus {arm}',
                     paired_delta_pp=('NA' if scores[retained[0],arm] is None else
                                      100*float(np.mean([scores[s,'TV-O']-scores[s,arm] for s in retained]))))
                for arm in CONTROLS]

    summaries = contrasts(full,seeds,'frozen_dev','all',len(gold),gold.sum())
    for seed in seeds:
        summaries += contrasts(full,[s for s in seeds if s!=seed],'leave_one_seed_out',seed,len(gold),gold.sum())
    details, support = [], []
    for topic in np.unique(topics):
        for mode,mask in [('leave_one_topic_out',topics!=topic),('topic_only',topics==topic)]:
            ap = ap_for(mask)
            summaries += contrasts(ap,seeds,mode,topic,mask.sum(),gold[mask].sum())
            details += [dict(scope=mode,subset=topic,seed=s,arm=a,candidates=int(mask.sum()),
                             positives=int(gold[mask].sum()),average_precision=value if value is not None else 'NA')
                        for (s,a),value in ap.items()]
            if mode=='topic_only':
                for arm in ARMS:
                    values=[ap[s,arm] for s in seeds]
                    support.append(dict(topic=topic,arm=arm,pairs=int(mask.sum()),positive=int(gold[mask].sum()),
                                        negative=int(mask.sum()-gold[mask].sum()),
                                        positive_rate=float(gold[mask].mean()),
                                        **{f'ap_seed_{s}':v if v is not None else 'NA' for s,v in zip(seeds,values,strict=True)},
                                        ap_seed_mean='NA' if values[0] is None else float(np.mean(values))))
    for row in summaries[:3]:
        np.testing.assert_allclose(row['paired_delta_pp'],results['comparisons'][row['comparison']]['delta_pp'],
                                   atol=1e-12,rtol=0)
    out.mkdir(parents=True,exist_ok=True)
    table(out/'DEV_POSTHOC_SENSITIVITY.csv',summaries)
    table(out/'DEV_TOPIC_AP_BY_SEED.csv',details)
    table(out/'DEV_TOPIC_SUPPORT.csv',support)
    table(out/'DEV_FULL_PRECISION_AP.csv',[
        dict(arm=a,**{f'ap_seed_{s}':full[s,a] for s in seeds},mean=np.mean([full[s,a] for s in seeds]),
             sample_sd=np.std([full[s,a] for s in seeds],ddof=1)) for a in ARMS])
    table(out/'DEV_FULL_PRECISION_PAIRED_DIFFERENCES.csv',[
        dict(comparison=f'TV-O minus {a}',**{f'delta_pp_seed_{s}':d for s,d in zip(seeds,delta,strict=True)},
             mean_delta_pp=np.mean(delta),sample_sd_delta_pp=np.std(delta,ddof=1),positive_seed_count=sum(d>0 for d in delta))
        for a in CONTROLS for delta in [[100*(full[s,'TV-O']-full[s,a]) for s in seeds]]])
    provenance = dict(scope='sealed Dev; original selected score vectors; no fitting or reselection',
                      sealed_manifest_sha256=sha(root/'EVIDENCE_MANIFEST.json'),
                      candidate_order_sha256=seal['evaluation/DEV_CANDIDATE_ORDER.csv']['sha256'],
                      score_sha256={f'{s}/{a}':seal[f'training/{s}/{a}.npy']['sha256'] for s,a in scores},
                      sensitivity_sha256=sha(out/'DEV_POSTHOC_SENSITIVITY.csv'),
                      topic_ap_sha256=sha(out/'DEV_TOPIC_AP_BY_SEED.csv'))
    (out/'DEV_SENSITIVITY_PROVENANCE.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    for mode in ('leave_one_seed_out','leave_one_topic_out','topic_only'):
        for arm in CONTROLS:
            values = [r['paired_delta_pp'] for r in summaries if r['scope']==mode and
                      r['comparison']==f'TV-O minus {arm}' and r['paired_delta_pp']!='NA']
            print(f'{mode} vs {arm}: {min(values):+.4f} to {max(values):+.4f} pp; {sum(v>0 for v in values)}/{len(values)} positive')


if __name__ == '__main__':
    main()
