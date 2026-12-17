"""Read official files; write new, versioned acquisition evidence only."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import hashlib
import importlib.metadata
import json
from pathlib import Path
import pickle
import re
import sys
import zipfile

sys.dont_write_bytecode = True
COMMIT = 'ab70f84949d9b49d72a146eaac470b78036934d5'
REPOSITORY = 'https://github.com/csu-signal/multimodal-coreference'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


class DataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {('numpy.core.multiarray', '_reconstruct'), ('numpy', 'ndarray'), ('numpy', 'dtype')}
        if (module, name) not in allowed:
            raise ValueError(f'Unexpected pickle global: {module}.{name}')
        return super().find_class(module, name)


def load_map(source):
    with (Path(source) / 'datasets/ecb/mention_map.pkl').open('rb') as f:
        return DataUnpickler(f).load()


def drive_listing(html):
    match = re.search(r"window\['_DRIVE_ivd'\]\s*=\s*'((?:\\.|[^'])*)'", html)
    if not match:
        return {'entries': [], 'complete': False, 'reason': 'No embedded file listing parsed'}
    raw = re.sub(r'\\x([0-9a-fA-F]{2})', lambda m: chr(int(m[1], 16)), match[1]).replace('\\/', '/')
    rows = json.loads(raw)[0]
    # An initial 50-item HTML page is not a complete Google Drive inventory.
    return {'entries': [{'file_id': r[0], 'name': r[2], 'mime_type': r[3]} for r in rows],
            'complete': False, 'reason': 'Initial public HTML listing; pagination not acquired'}


def audit(root):
    root = root.resolve()
    workspace = root.parents[1]
    deps = workspace / 'experiments/visdom_baseline/_deps'
    sys.path.insert(0, str(deps))
    import torch
    import numpy as np
    from PIL import Image

    source = root / f'sources/official/multimodal-coreference-{COMMIT}'
    archive = root / 'sources/official_ab70f849.zip'
    stamp = datetime.now(timezone(timedelta(hours=8))).isoformat()
    run = root / 'manifests' / ('audit_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    run.mkdir(parents=True, exist_ok=False)
    hashes = {p.relative_to(root).as_posix(): sha(p) for p in sorted(source.rglob('*')) if p.is_file()}
    with zipfile.ZipFile(archive) as z:
        assert z.comment.decode('ascii') == COMMIT
        for i in z.infolist():
            if not i.is_dir():
                target = source / Path(*Path(i.filename).parts[1:])
                assert hashlib.sha256(z.read(i)).hexdigest() == hashes[target.relative_to(root).as_posix()]
    mention_map = load_map(source)
    events = {str(k): m for k, m in mention_map.items() if m['men_type'] == 'evt'}
    image_rows = []
    images_by_doc = defaultdict(list)
    for p in sorted((source / 'data/ECB+').rglob('*.jpg')):
        error = None
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception as exc:
            error = str(exc)
        r = {'path': p.relative_to(root).as_posix(), 'document_id': p.parent.name + '.xml',
             'sha256': sha(p), 'bytes': p.stat().st_size, 'image_type': 'real',
             'provenance': 'Upstream README classifies data/ECB+ as actual images', 'readable': error is None,
             'error': error, 'mapping_level': 'document'}
        image_rows.append(r)
        if not error:
            images_by_doc[r['document_id']].append(r['path'])
    stats = {}
    for split in ('train', 'dev', 'test'):
        es = [m for m in events.values() if m['split'] == split]
        groups = Counter(m.get('predicted_topic') or m['topic'] for m in es)
        raw = Counter(str(m['gold_cluster']) for m in es)
        stats[split] = {'mentions': len(es), 'documents': len({m['doc_id'] for m in es}),
                        'raw_clusters': len(raw),
                        'topic_scoped_clusters': len({(m['topic'], str(m['gold_cluster'])) for m in es}),
                        'topics': sorted({int(m['topic']) for m in es}),
                        'official_candidate_groups': len(groups),
                        'official_candidate_pairs': sum(n * (n - 1) // 2 for n in groups.values()),
                        'documents_with_real_image': len({m['doc_id'] for m in es if images_by_doc[m['doc_id']]}),
                        'mentions_with_real_image': sum(bool(images_by_doc[m['doc_id']]) for m in es)}
    scopes = defaultdict(set)
    for m in events.values():
        scopes[str(m['gold_cluster'])].add((str(m['topic']), str(m['split'])))
    collisions = {k: sorted(v) for k, v in scopes.items() if len(v) > 1}
    existing = workspace / 'output/a1_ecb/mentions.jsonl'
    comparison = {'available': existing.exists()}
    if existing.exists():
        old = {r['document_id'] + '.xml_' + r['original_markable_id']: r
               for r in map(json.loads, existing.read_text(encoding='utf-8').splitlines())}
        merges = defaultdict(list)
        splits = defaultdict(set)
        for mid, m in events.items():
            if mid in old:
                merges[(m['topic'], str(m['gold_cluster']))].append(mid)
                splits[old[mid]['gold_cluster_id']].add((m['topic'], str(m['gold_cluster'])))
        diff = [{'topic_and_official_raw_cluster': k, 'mention_ids': ids,
                 'existing_xml_clusters': sorted({old[mid]['gold_cluster_id'] for mid in ids})}
                for k, ids in merges.items() if len({old[mid]['gold_cluster_id'] for mid in ids}) > 1]
        comparison = {'available': True, 'source': str(existing), 'source_sha256': sha(existing),
                      'only_official_ids': sorted(set(events) - set(old)),
                      'only_existing_ids': sorted(set(old) - set(events)),
                      'split_mismatches': [mid for mid in events.keys() & old.keys() if events[mid]['split'] != old[mid]['split']],
                      'official_merges_relative_to_existing': diff,
                      'official_splits_relative_to_existing': {k: sorted(v) for k, v in splits.items() if len(v) > 1}}
    listings = {}
    for split in ('train', 'dev', 'test'):
        html = root / f'sources/synthetic_drive_{split}.html'
        listings[split] = drive_listing(html.read_text(encoding='utf-8-sig')) if html.exists() else {'entries': [], 'complete': False}
        for r in listings[split]['entries']:
            mid = Path(r['name']).stem
            r['mention_id_exact_match'] = mid in events
            r['split_matches'] = mid in events and events[mid]['split'] == split
    image_duplicates = defaultdict(list)
    for r in image_rows:
        image_duplicates[r['sha256']].append(r['document_id'])
    cross_split_images = []
    doc_split = {m['doc_id']: m['split'] for m in events.values()}
    for digest, docs in image_duplicates.items():
        ss = sorted({doc_split[d] for d in docs if d in doc_split})
        if len(ss) > 1:
            cross_split_images.append({'sha256': digest, 'splits': ss, 'documents': sorted(set(docs))})
    blockers = [
        'Official trained Longformer/scorer bert/ and linear.chkpt are absent; no published checkpoint URL found in README.',
        'Official ViT/paired_* and first_pair_ViT/* tensors, dpos_longformer/* embeddings, and generated-image loader CustomDataset_org.py/CSV inputs are absent.',
        'Bundled coval lacks its coval/eval and coval/conll package; complete older public COVAL is available read-only elsewhere in this workspace.',
        'ensemble_clusterer.py uses undefined df_real and test_pairs_dict_original; linsem_predictor.py main uses undefined dpos_path and limits inference to test_pairs[0:10].',
        'Full synthetic-image inventory and bytes have not been acquired; public Drive initial listings expose only 50 entries per split. This does not prove remaining files are inaccessible.',
        'Real image mapping is document-level, not a verified mention-image alignment; official missing-image/pair-image handling is not reconstructable from published loader files.',
        'Official gold has raw-ID reuse across topics and a within-topic merge relative to the existing independent XML extraction; keep both sources unchanged and report the mismatch.',
        'Official oracle heuristic derives synonyms using each split gold labels; ensemble routing also uses coref_label. Such oracle results cannot unlock a leakage-free baseline pipeline.',
    ]
    environment = {'python': sys.version, 'executable': sys.executable, 'device': 'cpu',
                   'torch': torch.__version__, 'cuda_version': torch.version.cuda,
                   'cuda_available': torch.cuda.is_available(), 'gpu': None,
                   'dependencies': str(deps), 'packages': {}}
    for name in ['numpy', 'scipy', 'scikit-learn', 'transformers', 'Pillow', 'torch', 'pandas', 'pyhocon']:
        try:
            environment['packages'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            environment['packages'][name] = None
    readable = sum(r['readable'] for r in image_rows)
    with_image = sum(bool(images_by_doc[m['doc_id']]) for m in events.values())
    manifest = {
        'dataset_version': COMMIT, 'repository': REPOSITORY, 'audit_datetime': stamp,
        'DATASET_READY': False, 'B0_PIPELINE_READY': False,
        'num_documents': len({m['doc_id'] for m in events.values()}), 'num_mentions': len(events),
        'num_clusters': len(scopes), 'num_clusters_definition': 'Distinct original raw gold_cluster values; not globally unique event identities.',
        'topic_scoped_num_clusters': len({(m['topic'], str(m['gold_cluster'])) for m in events.values()}),
        'train_mentions': stats['train']['mentions'], 'dev_mentions': stats['dev']['mentions'], 'test_mentions': stats['test']['mentions'],
        'real_images': len(image_rows), 'readable_real_images': readable, 'synthetic_images': 0,
        'missing_images': len(events) - with_image,
        'count_units': {'real_images': 'Local upstream jpg assets, including unreadable assets', 'synthetic_images': 'Local acquired synthetic image assets; remote listing entries do not count',
                        'missing_images': 'Event mentions with no readable locally acquired document image; not number of unknown absent image assets'},
        'remote_synthetic_total': None, 'remote_synthetic_inventory_complete': False,
        'num_text_resource_directories': sum(p.is_dir() for p in (source / 'data/ECB+').iterdir()),
        'num_txt_resources': len(list((source / 'data/ECB+').rglob('*.txt'))),
        'unique_real_image_hashes': len(image_duplicates),
        'cross_split_identical_image_groups': len(cross_split_images),
        'split_statistics': stats, 'raw_cluster_scope_collisions': collisions,
        'existing_text_comparison': comparison,
        'code_license': 'No root LICENSE found; bundled COVAL has separate MIT license. Paper license is not assumed to license code/images.',
        'official_source': str(source), 'archive_sha256': sha(archive), 'archive_bytes': archive.stat().st_size,
        'archive_modified_datetime': datetime.fromtimestamp(archive.stat().st_mtime, timezone(timedelta(hours=8))).isoformat(),
        'source_files': len(hashes), 'blockers': blockers, 'environment': environment,
        'versioned_audit_directory': str(run),
    }
    dump(run / 'dataset_manifest.json', manifest)
    dump(run / 'source_sha256.json', hashes)
    dump(run / 'real_image_inventory.json', image_rows)
    dump(run / 'synthetic_remote_listing.json', listings)
    dump(run / 'cross_split_image_duplicates.json', cross_split_images)
    dump(root / 'manifests/dataset_manifest.json', manifest)
    for name in ['source_sha256.json', 'real_image_inventory.json', 'synthetic_remote_listing.json', 'cross_split_image_duplicates.json']:
        (root / 'manifests' / name).write_bytes((run / name).read_bytes())
    (root / 'manifests/latest_audit.txt').write_text(str(run), encoding='utf-8')
    split_table = '\n'.join(f"| {s} | {r['documents']} | {r['mentions']} | {r['raw_clusters']} | {r['topic_scoped_clusters']} | {r['official_candidate_pairs']} | {r['mentions_with_real_image']} |" for s, r in stats.items())
    report = f'''# Acquisition Audit

审计时间：{stamp}。`DATASET_READY=false`，`B0_PIPELINE_READY=false`。本报告只记真实文件统计与获取证据，不包含模型实验结果。

## A. 官方代码与环境

- Repository: [{REPOSITORY}]({REPOSITORY})；commit `{COMMIT}`，通过 `git ls-remote` 与归档 ZIP comment 双重核实。
- 下载文件：`sources/official_ab70f849.zip`，{archive.stat().st_size} bytes；SHA256 `{sha(archive)}`。获取文件时间 {manifest['archive_modified_datetime']}。
- 完整取得该提交归档中的 {len(hashes)} 个文件；逐文件与 ZIP 内容哈希相同。并不表示论文所需资源完整。
- 主要入口：`heuristic.py`、`linsem_predictor.py`、`ensemble_clusterer.py`、`Pipeline_Extract_Embeddings_org.ipynb`、`StableDiffusion.ipynb`。
- 根目录未发现 LICENSE；COVAL 目录的 MIT LICENSE 仅适用于该组件，未推断数据/图片许可。
- 原 `requirements.txt` 原样保存，包含 torch 2.0.1+cu118、transformers 4.32.0、numpy 1.23.5。当前只读复用旧实验 `_deps`，实测 torch {torch.__version__}、CUDA={torch.cuda.is_available()}；依赖版本差异见 manifest。系统默认 Python 3.13 与本轮 conda Python 3.11 分开记录。
- 公共基础模型配置能从脚本辨识：Longformer-base-4096、ViT、BEiT、SWIN、CLIP；所需任务训练 checkpoint 与中间文件未发布在此归档。没有用其他模型冒充它们。

## B. 文本、Gold 与官方 split

`mention_map.pkl` 含 {len(mention_map)} 条记录，其中 {len(events)} 条为 event，其余为 entity。通过受限反序列化读取。事件涉及 {manifest['num_documents']} 个文档；附带文本资源目录数是 {manifest['num_text_resource_directories']}，二者定义不同。

| Split | Event docs | Mentions | Raw clusters | Topic-scoped clusters | Official candidate pairs | Mentions with local real image |
|---|---:|---:|---:|---:|---:|---:|
{split_table}

划分逐条沿用官方 map 的 `split`，没有随机重分。train/dev 的 `predicted_topic` 为空时按原 `topic` 分组；test 按发布的 `predicted_topic` 分组（`helper.generate_mention_pairs`）。不能将旧 ECB+ topic-level preliminary 数字拿来和此协议直接比较。

Gold 标识有 {len(collisions)} 个跨 topic 重名值：raw 全局去重 {manifest['num_clusters']}，topic-scoped 去重 {manifest['topic_scoped_num_clusters']}。二者都不是手填论文值。命名空间信息单独保留，绝不把相同短数字跨 topic 当成同一现实事件，也不改原 map。

与现有只读 XML 提取结果比较，mention ID 和 split 全对齐，但官方 dev 的 topic 34 / raw cluster 3 将 `34_13ecb.xml_25` 与 `34_12ecb.xml_34`、`34_12ecb.xml_35` 合并，旧提取分为两簇。因此旧 dev cluster 数不能直接替代本轮。完整差异见 manifest。保留官方 gold，不自动修补。

## C. 图像与映射

- 官方仓库实际有 {len(image_rows)} 个 jpg，其中 {readable} 个能被 Pillow 完整 verify；内容哈希唯一数 {len(image_duplicates)}。real 类别依据作者 README，未声称逐图重新核验新闻来源。
- 官方 `data.py` 仅提供 document→多张 jpg 的映射。按 event.doc_id 可以得到文档级继承映射；不能声称提供了可靠的事件图像对齐。
- {with_image} 个 event mentions 有可读本地图像，{manifest['missing_images']} 个没有。missing_images 的单位是 mention，real_images 的单位是文件；不能相加。
- 生成图像目录：[作者 Google Drive](https://drive.google.com/drive/folders/1LZkczWkVgvjZpcUXY3RG4b-wnU2dGt5R)。root 及 train/dev/test HTML 均 HTTP 200，已保存证据；三个初始页面各返回 {', '.join(str(len(listings[s]['entries'])) for s in ('train','dev','test'))} 条。不是完整 inventory，不能由此宣称总共只有 150 张或资源失效。本地 synthetic_images=0；远端总数 unknown。
- Drive 可见文件名使用 `doc.xml_mention.jpg`，而 StableDiffusion notebook 保存名调用 `.replace('.xml_','_')`；映射命名不一致需要显式核查，不能猜测批量匹配。
- {len(cross_split_images)} 组相同图像字节出现在不同 split 文档；保留并报告，不能删掉以美化结果。后续须区分图像复用与 gold event leakage。

## D. 官方 evaluator 与复现阻塞

作者阈值连通分量聚类采用 `similarity > 0.5`，保留 singleton；原脚本把所有 mention 写入单个 evt 容器。仓库内 COVAL 缺少实际 eval/conll 实现；旧 `experiments/a1_ecb/sources/coval` 有完整公共源码，可只读复用并单独哈希，不将替代来源写成原提交组件。

''' + '\n'.join(f'{i + 1}. {b}' for i, b in enumerate(blockers)) + '''

官方发布的 CSV 只用于独立的缓存分数重放与 scorer 核验；不会冒充本次模型推理、B1、B2 或 B3。只有真实 B0 模型 pipeline 恢复并通过无泄漏检查后才能继续。

## 文件与取证

`manifests/dataset_manifest.json` 为最新视图，每次审计先保存不可覆盖的 audit_<timestamp>/。逐文件 SHA、图片清单、远端可见列表和跨 split 图像复用清单同时保存。GitHub API 本次触发 rate limit，已用 Git 与固定 commit codeload 成功取得归档；不是资源永久不可用。

未读取或写入 Dataset V1、Training_Dataset_V1 和冻结 Gold；旧文本代码、数据及历史结果只读。审计不提出 Ours 结论。
'''
    (run / 'acquisition_audit.md').write_text(report, encoding='utf-8')
    (root / 'reports/acquisition_audit.md').write_text(report, encoding='utf-8')
    print(json.dumps({k: manifest[k] for k in ['DATASET_READY', 'num_documents', 'num_mentions', 'num_clusters', 'topic_scoped_num_clusters', 'real_images', 'synthetic_images', 'missing_images', 'cross_split_identical_image_groups']}, indent=2))
    return manifest


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    audit(ap.parse_args().root)
