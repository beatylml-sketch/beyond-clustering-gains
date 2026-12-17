"""An auditable view over upstream annotations; no gold repair or resplitting."""
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
sys.path.insert(0, str(WORKSPACE / 'experiments/visdom_baseline/_deps'))
sys.path.insert(0, str(ROOT / 'scripts'))
from acquisition_audit import COMMIT, load_map


def official_source():
    return ROOT / f'sources/official/multimodal-coreference-{COMMIT}'


def official_helper():
    spec = importlib.util.spec_from_file_location('multimodal_ecbplus_official_helper', official_source() / 'helper.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def convert_event(mid, item, image_paths):
    """Keep all original labels; scope is metadata, never a replacement gold."""
    paths = sorted(image_paths)
    return {
        'mention_id': str(mid), 'document_id': item['doc_id'], 'topic_id': str(item['topic']),
        'text': item['mention_text'], 'trigger': item['mention_text'],
        'context': item['sentence'],
        'document_context': item['bert_doc'].replace('<m>', '').replace('</m>', ''),
        'image_path': paths[0] if paths else None, 'image_paths': paths,
        'image_type': 'real' if paths else 'missing', 'image_mapping_level': 'document',
        'image_primary_policy': 'lexicographically first readable document image; all candidates retained',
        'gold_cluster_id': item['gold_cluster'], 'gold_cluster_scope': str(item['topic']),
        'scoped_gold_cluster_id': json.dumps([str(item['topic']), str(item['gold_cluster'])], separators=(',', ':')),
        'split': item['split'],
        'candidate_group_id': str(item.get('predicted_topic') or item['topic']),
        'official_predicted_topic': item.get('predicted_topic'),
    }


def validate_mentions(mentions):
    seen, cluster_splits, doc_splits, topic_splits = set(), defaultdict(set), defaultdict(set), defaultdict(set)
    for m in mentions:
        mid = m['mention_id']
        if mid in seen:
            raise ValueError(f'Duplicate mention: {mid}')
        seen.add(mid)
        if m['split'] not in {'train', 'dev', 'test'}:
            raise ValueError('Unexpected split')
        # Short raw labels in ECB+ are local; a repeated number is not a shared event.
        cluster_splits[(str(m['gold_cluster_scope']), str(m['gold_cluster_id']))].add(m['split'])
        doc_splits[m['document_id']].add(m['split'])
        topic_splits[m['topic_id']].add(m['split'])
        if m['image_type'] not in {'real', 'synthetic', 'missing'}:
            raise ValueError('Unknown image provenance')
        if (m['image_path'] is None) != (m['image_type'] == 'missing'):
            raise ValueError('Image path and condition disagree')
    for name, scopes in [('cluster', cluster_splits), ('document', doc_splits), ('topic', topic_splits)]:
        bad = [k for k, s in scopes.items() if len(s) > 1]
        if bad:
            raise ValueError(f'Cross-split {name} leakage: {bad[:3]}')
    return {'mentions': len(seen), 'cross_split_cluster_leaks': 0, 'cross_split_document_leaks': 0,
            'cross_split_topic_leaks': 0, 'cluster_identity_scope': '(topic, original gold_cluster)'}


def canonical_pair(a, b):
    if a == b:
        raise ValueError('Self pair')
    return tuple(sorted((str(a), str(b))))


def pair_records(mentions, pairs, split):
    """Check candidates independently of labels, then attach gold for evaluation."""
    index = {m['mention_id']: m for m in mentions}
    seen = set()
    for a, b in pairs:
        key = canonical_pair(a, b)
        if key in seen:
            raise ValueError(f'Duplicate or reversed pair: {key}')
        seen.add(key)
        left, right = index[a], index[b]
        if left['split'] != split or right['split'] != split:
            raise ValueError('Pair split leakage')
        if left['candidate_group_id'] != right['candidate_group_id']:
            raise ValueError('Pair outside official candidate group')
        if left['topic_id'] != right['topic_id']:
            raise ValueError('Cross-topic grouping needs separate upstream audit')
        yield {'mention_id_1': key[0], 'mention_id_2': key[1],
               'same_event': int(left['gold_cluster_id'] == right['gold_cluster_id']),
               'split': split, 'candidate_group_id': left['candidate_group_id']}


def build_interface(destination):
    """No candidate pruning by gold, oracle synonyms, or cached scores."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    original = load_map(official_source())
    event_map = {str(k): m for k, m in original.items() if m['men_type'] == 'evt'}
    inventory = json.loads((ROOT / 'manifests/real_image_inventory.json').read_text(encoding='utf-8'))
    images = defaultdict(list)
    for item in inventory:
        if item['readable']:
            images[item['document_id']].append(item['path'])
    mentions = [convert_event(mid, m, images[m['doc_id']]) for mid, m in sorted(event_map.items())]
    result = validate_mentions(mentions)
    with (destination / 'mentions.jsonl').open('x', encoding='utf-8') as f:
        for m in mentions:
            f.write(json.dumps(m, ensure_ascii=False) + '\n')
    helper = official_helper()
    result['pairs'] = {}
    for split in ('train', 'dev', 'test'):
        # Run the actual upstream candidate function; do not reimplement its grouping.
        pairs = helper.generate_mention_pairs(event_map, split)
        counts = {'n': 0, 'positive': 0, 'negative': 0}
        with (destination / f'{split}_pairs.jsonl').open('x', encoding='utf-8') as f:
            for p in pair_records(mentions, pairs, split):
                f.write(json.dumps(p) + '\n')
                counts['n'] += 1
                counts['positive' if p['same_event'] else 'negative'] += 1
        assert counts['n'] == len(pairs)
        result['pairs'][split] = counts
    result['candidate_policy'] = 'Unpruned original helper.generate_mention_pairs; no gold supplied to candidate selection'
    result['official_B0_candidate_policy'] = 'lh_oracle pruning differs; this interface does not pretend to be its replacement'
    (destination / 'validation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result
