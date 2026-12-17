"""Reuse verified local metrics and the complete public COVAL implementation."""
from collections import defaultdict
import importlib.util
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
sys.path.insert(0, str(WORKSPACE / 'experiments/visdom_baseline/_deps'))


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VERIFIED_METRICS_PATH = WORKSPACE / 'experiments/b0_ecb/src/run.py'
COVAL_PATH = WORKSPACE / 'experiments/a1_ecb/sources/coval/coval-master/coval/eval/evaluator.py'
verified = load_source('existing_ecb_metrics', VERIFIED_METRICS_PATH)
coval = load_source('complete_public_coval', COVAL_PATH)


def pair_metrics(labels, scores, threshold=0.5):
    import numpy as np
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.shape != labels.shape or not len(labels):
        raise ValueError('Nonempty, aligned label/score vectors required')
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError('Invalid gold labels or scores')
    result = verified.pair_metrics(labels, scores, threshold)
    if len(set(labels.tolist())) < 2:
        result['ROC_AUC'] = result['PR_AUC'] = result['Average_Precision'] = None
        result['ranking_metrics_status'] = 'undefined: single-class subset'
    return result


def cluster_metrics(gold_map, prediction_map):
    if gold_map.keys() != prediction_map.keys() or not gold_map:
        raise ValueError('Exactly one prediction per gold mention required')
    gold, pred = defaultdict(list), defaultdict(list)
    for mid, label in gold_map.items():
        gold[str(label)].append(mid)
        pred[str(prediction_map[mid])].append(mid)
    gs, ps = [tuple(c) for c in gold.values()], [tuple(c) for c in pred.values()]
    gm, pm = {m: c for c in gs for m in c}, {m: c for c in ps for m in c}
    infos = {'evt': (gs, ps, pm, gm)}
    result = {}
    for name, fn in [('MUC', coval.muc), ('B3', coval.b_cubed), ('CEAF_e', coval.ceafe)]:
        r, p, f = coval.evaluate_documents(infos, fn)
        result[name] = {'precision': float(p), 'recall': float(r), 'f1': float(f)}
    result['CoNLL_F1'] = sum(result[k]['f1'] for k in ['MUC', 'B3', 'CEAF_e']) / 3
    local = verified.clusters_metrics([set(c) for c in gs], [set(c) for c in ps])
    for key in ['MUC', 'B3', 'CEAF_e']:
        for metric in ['precision', 'recall', 'f1']:
            if abs(result[key][metric] - local[key][metric]) > 1e-10:
                raise AssertionError((key, metric, result[key][metric], local[key][metric]))
    result['independent_scorer_agreement'] = True
    result['mentions'] = len(gold_map)
    result['gold_clusters'] = len(gs)
    result['predicted_clusters'] = len(ps)
    result['singleton_policy'] = 'included; all mentions retained'
    result['container_policy'] = 'single evt, matching upstream keyfile generation'
    return result
