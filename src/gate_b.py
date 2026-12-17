"""Approval-gated V1.1 dev-only runner. The static and synthetic modes do not fit."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import subprocess
import time


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def atomic_json(path, data):
    pending = path.with_suffix(path.suffix + '.tmp')
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    pending.replace(path)


def atomic_torch(path, data, torch):
    pending = path.with_suffix('.tmp')
    torch.save(data, pending)
    pending.replace(path)


@contextmanager
def run_lock(path):
    """Windows releases this lock even if a worker is terminated."""
    import msvcrt

    with path.open('a+b') as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError(f'Another process owns {path}') from error
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pair_digest(ids, data):
    digest = hashlib.sha256()
    for a, b, y in zip(data['ii'], data['jj'], data['y'], strict=True):
        digest.update((json.dumps([*sorted((ids[a], ids[b])), int(y)], separators=(',', ':')) + '\n').encode())
    return digest.hexdigest()


def strict_pairs(common, split, documents):
    original = common.data(split)
    mask = documents[original['ii']] != documents[original['jj']]
    return {key: original[key][mask] for key in ('ii', 'jj', 'y')}


def build_inputs(config, text, vision, stats, np):
    views = {}
    for arm, spec in config['input']['arms'].items():
        metadata = np.zeros_like(stats)
        metadata[:, spec['stats']] = stats[:, spec['stats']]
        image = vision if spec['vision'] == 'observed' else np.zeros_like(vision)
        views[arm] = np.concatenate((text, image, metadata), axis=1).astype(np.float32)
    return views


def static_contract(config, research, audit, common, np):
    for directory, entries in ((research, config['data']['source_sha256']),
                               (audit, config['data']['audit_sha256'])):
        for relative, digest in entries.items():
            path = (directory / relative).resolve()
            if not path.is_relative_to(directory) or sha(path) != digest:
                raise ValueError(f'Changed or out-of-root input: {relative}')
    previous = read(audit / 'EVIDENCE_MANIFEST.json')
    if (previous['verification']['2A2_0'] != config['approval']['pass_2A2_0'] or
            previous['dataset_upstream_commit'] != config['upstream_commit'] or
            previous['strict_candidates'] != config['data']['strict']):
        raise ValueError('Gate A, upstream commit or split lock mismatch')
    mentions = common.mentions()
    ids = [m['mention_id'] for m in mentions]
    docs = np.array([m['document_id'] for m in mentions])
    topics = np.array([m['topic_id'] for m in mentions])
    splits = np.array([m['split'] for m in mentions])
    common.validate_mentions(mentions)
    for split in ('train', 'dev'):
        fold = strict_pairs(common, split, docs)
        summary = config['data']['strict'][split]
        assert len(fold['y']) == summary['strict_pairs'] and int(fold['y'].sum()) == summary['strict_positive']
        assert pair_digest(ids, fold) == summary['strict_pair_id_label_sha256']
        assert np.all(splits[fold['ii']] == split) and np.all(splits[fold['jj']] == split)
        assert np.array_equal(topics[fold['ii']], topics[fold['jj']])
    assets = research / 'experiments/multimodal_ecbplus/assets'
    e5, vit = assets / 'e5_20261102T030002037658Z', assets / 'vision_20261102T031126741264Z'
    assert read(e5 / 'mention_ids.json') == ids == read(vit / 'mention_ids.json')
    paths = read(vit / 'image_paths.json')
    assert len(paths) == len(set(paths))
    assert np.load(e5 / 'embeddings.npy', mmap_mode='r').shape == (len(ids), 768)
    assert np.load(vit / 'image_raw.npy', mmap_mode='r').shape == (len(paths), 768)
    indexed = set(paths)
    document_splits = {m['document_id']: m['split'] for m in mentions if m['split'] in ('train','dev')}
    visual, seen_docs = {}, set()
    with (audit / 'VISUAL_RESOURCE_MANIFEST.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['record_type'] == 'image':
                visual[row['path']] = row
            elif row['record_type'] == 'observed_document_inventory' and row['split'] in ('train','dev'):
                doc, split, pool = row['document_id'], row['split'], row['paths']
                assert doc not in seen_docs and document_splits[doc] == split
                assert pool == sorted(set(pool)) and set(pool) <= indexed
                assert all(visual[p]['readable'] and visual[p]['document_id'] == doc and
                           visual[p]['splits'] == [split] and visual[p]['image_type'] == row['origin_by_path'][p]
                           for p in pool)
                seen_docs.add(doc)
    assert seen_docs == set(document_splits)
    print('PASS: hashes, Gate A, train/dev pair IDs and labels, text/vision indices and pools; test archive hash only')
    return mentions


def inputs(config, research, audit, mentions, np):
    assets = research / 'experiments/multimodal_ecbplus/assets'
    e5 = assets / 'e5_20261102T030002037658Z'
    vit = assets / 'vision_20261102T031126741264Z'
    ids = [m['mention_id'] for m in mentions]
    assert read(e5 / 'mention_ids.json') == ids == read(vit / 'mention_ids.json')
    frozen_vision = np.load(vit / 'image_raw.npy', mmap_mode='r')
    text = np.load(e5 / 'embeddings.npy')
    indices = {p: i for i, p in enumerate(read(vit / 'image_paths.json'))}
    assert frozen_vision.shape == (len(indices), 768) and text.shape == (len(ids), 768)
    assert np.isfinite(text).all() and np.isfinite(frozen_vision).all()
    image_index, pools = {}, {}
    with (audit / 'VISUAL_RESOURCE_MANIFEST.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['record_type'] == 'image':
                image_index[row['path']] = row
            elif row['record_type'] == 'observed_document_inventory' and row['split'] in ('train', 'dev'):
                pool = row['paths']
                counts = {'real': 0, 'synthetic': 0, 'unknown': 0}
                for path in pool:
                    image = image_index[path]
                    assert image['readable'] and image['document_id'] == row['document_id']
                    assert image['splits'] == [row['split']]
                    counts[image['image_type']] += 1
                vector = frozen_vision[[indices[p] for p in pool]].mean(0) if pool else np.zeros(768, np.float32)
                vector = vector / max(float(np.linalg.norm(vector)), 1e-12)
                pools[row['document_id']] = (vector, [len(pool), int(not pool), *counts.values()])
    vision = np.zeros_like(text)
    stats = np.zeros((len(ids), 5), np.float32)
    for i, mention in enumerate(mentions):
        if mention['split'] in ('train', 'dev'):
            vision[i], stats[i] = pools[mention['document_id']]
    return build_inputs(config, text, vision, stats, np)


def capacity(config, common, np, torch):
    text = np.ones((4, 768), np.float32)
    visual = np.arange(4 * 768, dtype=np.float32).reshape(4, 768) / 4096
    stats = np.array([[0, 1, 0, 0, 0], [2, 0, 1, 1, 0], [3, 0, 0, 2, 1], [1, 0, 1, 0, 0]], np.float32)
    arms = build_inputs(config, text, visual, stats, np)
    assert list(arms) == config['random_process']['arm_order']
    assert not arms['T'][:, 768:].any()
    assert not arms['TV-M'][:, 768:1536].any() and not arms['TV-S'][:, 768:1536].any()
    assert np.array_equal(arms['TV-O'][:, 1536:], arms['TV-S'][:, 1536:])
    assert np.array_equal(arms['TV-M'][:, 1536:1538], arms['TV-O'][:, 1536:1538])
    counts = {}
    for name, vectors in arms.items():
        phi = common.pair_features(vectors, np.array([0, 1]), np.array([2, 3]))
        assert phi.shape == (2, config['model']['pair_dim']) and np.isfinite(phi).all()
        head = common.make_model(phi.shape[1], 'mlp')
        counts[name] = sum(p.numel() for p in head.parameters())
        assert counts[name] == config['model']['params']
        assert head(torch.from_numpy(phi)).shape == (2, 1)
    for key in ('T','TV-M','TV-S'):
        assert np.array_equal(arms[key][:, :768], text)
    print('PASS: synthetic tensor interfaces and head counts', counts)
    return counts


def receipt(config_sha, config_path, approver_file, phase):
    approval = read(approver_file)
    if (approval.get('status') != 'APPROVED' or approval.get('config_sha256') != config_sha or
            phase not in approval.get('phases', []) or not approval.get('approved_by') or
            not approval.get('approved_at') or approval.get('runner_sha256') != sha(Path(__file__))):
        raise ValueError('Human approval for this exact configuration, runner and phase is required')
    for name in ('preregistration', 'data_manifest'):
        item = approval[name]
        if sha(config_path.parent / item['file']) != item['sha256']:
            raise ValueError(f'Approved {name} changed')
    data = read(config_path.parent / approval['data_manifest']['file'])
    if data != read(config_path)['data']:
        raise ValueError('Approved data manifest differs from the configuration')
    return sha(approver_file)


def rng_batches(n, seed, epoch, np):
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    order, reverse = rng.permutation(n), rng.random(n) < .5
    seal = hashlib.sha256(order.astype('<i8').tobytes() + reverse.tobytes()).hexdigest()
    return order, reverse, seal


def model_digest(model):
    digest = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        digest.update(key.encode())
        digest.update(tensor.detach().numpy().tobytes())
    return digest.hexdigest()


def score(model, views, fold, mean, scale, batch, common, np, torch):
    result = np.empty(len(fold['y']), np.float32)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(result), batch):
            idx = slice(start, start + batch)
            a, b = fold['ii'][idx], fold['jj'][idx]
            ab = (common.pair_features(views, a, b) - mean) / scale
            ba = (common.pair_features(views, b, a) - mean) / scale
            logit = (model(torch.from_numpy(ab)) + model(torch.from_numpy(ba))) * .5
            result[idx] = torch.sigmoid(logit.flatten()).numpy()
    return result


def subset(fold, limit, np):
    count = limit // 2
    ids = np.sort(np.concatenate([np.flatnonzero(fold['y'] == label)[:count] for label in (0, 1)]))
    if len(ids) != limit:
        raise ValueError('Insufficient rows for the frozen smoke design')
    return {key: values[ids] for key, values in fold.items()}


def resources(path):
    import psutil
    import shutil

    process = psutil.Process()
    mem = process.memory_info()
    cpu = process.cpu_times()
    return dict(cpu_seconds=cpu.user + cpu.system, rss_bytes=mem.rss,
                peak_rss_bytes=getattr(mem, 'peak_wset', mem.rss),
                available_ram_bytes=psutil.virtual_memory().available, free_disk_bytes=shutil.disk_usage(path).free)


def check_inputs(views, train, common, np):
    assert all(v.shape[1] == 1541 and np.isfinite(v).all() for v in views.values())
    assert all(np.array_equal(v[:, :768], views['T'][:, :768]) for v in views.values())
    assert not views['T'][:, 768:].any()
    assert not views['TV-M'][:, 768:1536].any() and not views['TV-S'][:, 768:1536].any()
    assert np.array_equal(views['TV-O'][:, 1536:], views['TV-S'][:, 1536:])
    assert np.array_equal(views['TV-M'][:, 1536:1538], views['TV-O'][:, 1536:1538])
    assert not views['TV-M'][:, 1538:].any() and views['TV-O'][:, 768:1536].any()
    stats = views['TV-O'][:, 1536:]
    used = np.unique(np.r_[train['ii'], train['jj']])
    assert np.array_equal(stats[used, 0], stats[used, 2:].sum(axis=1))
    assert np.array_equal(stats[used, 1], stats[used, 0] == 0)
    return {a:int(np.count_nonzero(np.ptp(common.pair_features(
        v, train['ii'][:2048], train['jj'][:2048]), axis=0))) for a,v in views.items()}


def seed_worker(seed, args, folder):
    command = [sys.executable, '-X', 'utf8', '-B', '-u', str(Path(__file__).resolve()), 'train',
               '--research', str(args.research), '--audit', str(args.audit),
               '--config', str(args.config.resolve()), '--approved', str(args.approved.resolve()),
               '--smoke-receipt', str(args.smoke_receipt.resolve()), '--output', str(folder), '--seed', str(seed)]
    print(f'Launch seed {seed}', flush=True)
    with (folder / f'worker_{seed}.log').open('a', encoding='utf-8') as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


def seal_training(args, folder, binding, seeds):
    with run_lock(folder / 'coordinator.lock'):
        if (folder / 'train_receipt.json').is_file():
            return
        started = time.perf_counter()
        pending = [s for s in seeds if not (folder / str(s) / 'seed_receipt.json').is_file()]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(seed_worker, s, args, folder) for s in pending]
            for job in jobs:
                job.result()
        proofs = {}
        for seed in seeds:
            path = folder / str(seed)
            proof = read(path / 'seed_receipt.json')
            assert proof['binding'] == binding and proof['seed'] == seed
            for file, digest in proof['sealed'].items():
                assert sha(path / file) == digest, (seed, file)
            proofs[str(seed)] = proof
        save(folder / 'train_receipt.json', dict(status='COMPLETE', phase='train', **binding, seeds=seeds,
             seed_receipts=proofs, elapsed_seconds=time.perf_counter()-started, parallel_seeds=args.workers,
             selected_sha256={s:p['sealed']['selected.json'] for s,p in proofs.items()},
             history_sha256={s:p['sealed']['history.json'] for s,p in proofs.items()}))


def fit(config, mode, args, config_sha, mentions, common, np, torch):
    from copy import deepcopy
    from sklearn.metrics import average_precision_score

    timer = time.perf_counter()
    folder = args.output.resolve()
    if folder.is_relative_to(args.research):
        raise ValueError('Output must be outside the frozen research tree')
    if args.seed is None:
        folder.mkdir(parents=True, exist_ok=mode == 'train' and args.resume)
    ts = config['training']
    torch.set_num_threads(ts['threads'])
    torch.use_deterministic_algorithms(True)
    docs = np.array([m['document_id'] for m in mentions])
    train, dev = [strict_pairs(common, split, docs) for split in ('train', 'dev')]
    smoke = config['smoke']
    if mode == 'smoke':
        train, dev = subset(train, smoke['train_rows'], np), subset(dev, smoke['dev_rows'], np)
    ids = [m['mention_id'] for m in mentions]
    binding = dict(config_sha256=config_sha, runner_sha256=sha(Path(__file__)), approval_sha256=sha(args.approved),
                   train_rows=len(train['y']), dev_rows=len(dev['y']), dev_pair_id_label_sha256=pair_digest(ids, dev))
    if mode == 'train':
        binding['smoke_receipt_sha256'] = sha(args.smoke_receipt)
    binder = folder / 'run_binding.json'
    if args.seed is None and not binder.exists():
        save(binder, binding)
    if read(binder) != binding:
        raise ValueError('Output does not belong to this sealed run')
    if mode == 'train' and args.seed is None:
        seal_training(args, folder, binding, ts['seeds'])
        return
    n = len(train['y'])
    views = inputs(config, args.research, args.audit, mentions, np)
    active = check_inputs(views, train, common, np)
    means = {arm: common.scaler(vectors, None, train, 'text') for arm, vectors in views.items()}
    for mean, scale in means.values():
        assert mean.shape == scale.shape == (config['model']['pair_dim'],) and np.min(scale) >= .000099
    weight = float((train['y'] == 0).sum() / (train['y'] == 1).sum())
    loss_function = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight))
    baseline_state = {}
    smoke_checks = {}
    for seed in ([smoke['seed']] if mode == 'smoke' else [args.seed]):
        path = folder / str(seed)
        path.mkdir(exist_ok=True)
        models, optimum, initial = {}, {}, {}
        for arm in views:
            torch.manual_seed(seed)
            model = common.make_model(config['model']['pair_dim'], 'mlp')
            assert sum(p.numel() for p in model.parameters()) == config['model']['params']
            optimizer = torch.optim.AdamW(model.parameters(), lr=ts['lr'], weight_decay=ts['weight_decay'])
            models[arm] = (model, optimizer)
            initial[arm] = model_digest(model)
        assert len(set(initial.values())) == 1
        baseline_state[str(seed)] = initial
        history = []
        resume = path / 'resume.pt'
        if resume.is_file():
            saved = torch.load(resume, map_location='cpu', weights_only=True)
            assert saved['binding'] == binding and saved['initial'] == initial
            history, optimum = saved['history'], saved['optimum']
            for arm, (model, optimizer) in models.items():
                model.load_state_dict(saved['heads'][arm])
                optimizer.load_state_dict(saved['optimizers'][arm])
            print(f'RESUME seed {seed} after epoch {len(history)}', flush=True)
        for epoch in range(len(history)+1, (smoke['epochs'] if mode == 'smoke' else ts['epochs']) + 1):
            if optimum and all(epoch - 1 - best['epoch'] >= ts['patience'] for best in optimum.values()):
                break
            order, reverse, epoch_sha = rng_batches(n, seed, epoch, np)
            if mode == 'smoke':
                same_order, same_reverse, same_hash = rng_batches(n, seed, epoch, np)
                assert np.array_equal(order, same_order) and np.array_equal(reverse, same_reverse)
                assert epoch_sha == same_hash and epoch_sha != rng_batches(n, seed, epoch + 1, np)[2]
            summary = dict(epoch=epoch, random_order_and_swap_sha256=epoch_sha, arms={})
            for arm, (head, optimizer) in models.items():
                arm_start, arm_cpu = time.perf_counter(), time.process_time()
                head.train()
                x, (mean, scale) = views[arm], means[arm]
                loss_sum = 0.0
                for start in range(0, n, ts['batch']):
                    idx = order[start:start + ts['batch']]
                    a, b = train['ii'][idx], train['jj'][idx]
                    flip = reverse[start:start + len(idx)]
                    left, right = np.where(flip, b, a), np.where(flip, a, b)
                    phi = common.pair_features(x, left, right)
                    phi -= mean
                    phi /= scale
                    gold = torch.from_numpy(train['y'][idx].astype(np.float32))
                    optimizer.zero_grad(set_to_none=True)
                    loss = loss_function(head(torch.from_numpy(phi)).flatten(), gold)
                    if not torch.isfinite(loss):
                        raise ValueError(f'Non-finite loss: {seed}/{arm}/{epoch}')
                    loss.backward()
                    if mode == 'smoke':
                        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
                    optimizer.step()
                    loss_sum += float(loss.detach()) * len(gold)
                scores = score(head, x, dev, mean, scale, ts['batch'], common, np, torch)
                if not np.isfinite(scores).all():
                    raise ValueError(f'Non-finite dev scores: {seed}/{arm}/{epoch}')
                summary['arms'][arm] = dict(loss=loss_sum/n, seconds=time.perf_counter()-arm_start,
                                            cpu_seconds=time.process_time()-arm_cpu)
                if mode == 'train':
                    current = float(average_precision_score(dev['y'], scores))
                    summary['arms'][arm]['dev_ap'] = current
                    if arm not in optimum or current > optimum[arm]['ap'] + ts['min_ap_delta']:
                        optimum[arm] = dict(ap=current, epoch=epoch, head=deepcopy(head.state_dict()),
                                            scores=torch.from_numpy(scores.copy()))
                else:
                    checkpoint = path / f'{arm}.pt'
                    atomic_torch(checkpoint, dict(head=head.state_dict(), optimizer=optimizer.state_dict()), torch)
                    restored = torch.load(checkpoint, map_location='cpu', weights_only=True)
                    replica = common.make_model(config['model']['pair_dim'], 'mlp')
                    replica.load_state_dict(restored['head'])
                    resumed = torch.optim.AdamW(replica.parameters(), lr=ts['lr'], weight_decay=ts['weight_decay'])
                    resumed.load_state_dict(restored['optimizer'])
                    assert resumed.state_dict()['state'] and model_digest(replica) != initial[arm]
                    np.testing.assert_array_equal(scores, score(replica, x, dev, mean, scale, ts['batch'], common, np, torch))
                    _, units = np.unique([mentions[i]['topic_id'] for i in dev['ii']], return_inverse=True)
                    k = int(units.max()) + 1
                    trial = np.vstack([np.ones(k, int), np.arange(1, k+1)])
                    expected = [average_precision_score(dev['y'], scores, sample_weight=row[units]) for row in trial]
                    np.testing.assert_allclose(weighted_ap(dev['y'], scores, units, trial, np), expected, atol=1e-12, rtol=0)
                    pair_threshold, _ = common.verified.select_threshold(dev['y'], scores)
                    assert math.isfinite(common.pair_metrics(dev['y'], scores, pair_threshold)['f1'])
                    smoke_checks[arm] = dict(finite_forward_backward=True, restored_scores_identical=True,
                       weighted_ap_matches_sklearn=True, checkpoint_sha256=sha(checkpoint),
                       nominal_parameters=config['model']['params'], varying_smoke_pair_coordinates=active[arm])
            summary['resources'] = resources(path)
            history.append(summary)
            if mode == 'train':
                atomic_torch(resume, dict(binding=binding, initial=initial, history=history, optimum=optimum,
                             heads={a:m.state_dict() for a,(m,_) in models.items()},
                             optimizers={a:o.state_dict() for a,(_,o) in models.items()}), torch)
            atomic_json(path / 'history.json', history)
            print(f'COMMIT seed {seed} epoch {epoch}', flush=True)
        atomic_json(path / 'history.json', history)
        if mode == 'train':
            selected = {}
            files = ['history.json', 'selected.json']
            for arm,best in optimum.items():
                mean, scale = means[arm]
                atomic_torch(path/f'{arm}.pt', dict(state_dict=best['head'],mean=torch.from_numpy(mean),
                             scale=torch.from_numpy(scale)), torch)
                tmp_scores = path / f'{arm}.tmp.npy'
                np.save(tmp_scores,best['scores'].numpy())
                tmp_scores.replace(path / f'{arm}.npy')
                selected[arm] = dict(best_dev_ap=best['ap'],epoch=best['epoch'],score_sha256=sha(path/f'{arm}.npy'),
                                     checkpoint_sha256=sha(path/f'{arm}.pt'))
                files.extend([f'{arm}.pt',f'{arm}.npy'])
            atomic_json(path / 'selected.json', selected)
            atomic_json(path / 'seed_receipt.json', dict(binding=binding, seed=seed, epochs=len(history),
                        initial_state_sha256=initial, positive_weight=weight, resources=resources(path),
                        elapsed_seconds=time.perf_counter()-timer,torch=str(torch.__version__),
                        sealed={file:sha(path/file) for file in files}))
    if mode == 'smoke':
        import platform
        import psutil
        import sklearn

        assert set(smoke_checks) == set(views)
        save(folder/'smoke_receipt.json', dict(status='PASS', phase=mode, **binding, arms=smoke_checks,
             initial_state_sha256=baseline_state, resources=resources(folder), torch=str(torch.__version__),
             numpy=np.__version__, sklearn=sklearn.__version__, python=platform.python_version(),
             os=platform.platform(), cpu_physical=psutil.cpu_count(logical=False),
             cpu_logical=psutil.cpu_count(), torch_threads=torch.get_num_threads(),
             elapsed_seconds=time.perf_counter()-timer,
             recorded_at=datetime.now(timezone.utc).isoformat()))


def weighted_ap(labels, scores, topic_index, sampled, np, block=128):
    """Equivalent to sklearn non-interpolated AP with integer topic sample weights."""
    order = np.argsort(-scores, kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), len(labels) - 1]
    starts = np.r_[0, ends[:-1] + 1]
    positive = labels[order].astype(bool)
    units = topic_index[order]
    keep = np.add.reduceat(positive.astype(np.int64), starts) > 0
    if not keep.any():
        return np.full(len(sampled), np.nan)
    belongs = np.equal(np.arange(sampled.shape[1])[:, None], units)
    positives = belongs & positive
    total_by_topic = np.ascontiguousarray(np.cumsum(belongs, axis=1)[:, ends[keep]], dtype=float)
    tp_by_topic = np.ascontiguousarray(np.cumsum(positives, axis=1)[:, ends[keep]], dtype=float)
    increments = np.ascontiguousarray(np.add.reduceat(positives.astype(np.int64),
                                                      starts, axis=1)[:, keep], dtype=float)
    result = np.empty(len(sampled), float)
    for start in range(0, len(sampled), block):
        weight = sampled[start:start + block]
        tp = weight @ tp_by_topic
        total = weight @ total_by_topic
        inc = weight @ increments
        precision = np.divide(tp, total, out=np.zeros_like(tp, dtype=float), where=total > 0)
        result[start:start + block] = np.divide((inc * precision).sum(axis=1), tp[:, -1],
            out=np.full(len(weight), np.nan), where=tp[:, -1] > 0)
    return result


def evaluate(config, args, config_sha, mentions, common, np):
    from sklearn.metrics import average_precision_score, roc_curve
    trained = read(args.training_output / 'train_receipt.json')
    if (trained['phase'] != 'train' or trained['status'] != 'COMPLETE' or
            trained['config_sha256'] != config_sha or trained['runner_sha256'] != sha(Path(__file__)) or
            trained['approval_sha256'] != sha(args.approved) or trained['seeds'] != config['training']['seeds']):
        raise ValueError('Matching completed formal training is required')
    out = args.output.resolve()
    if out.is_relative_to(args.research):
        raise ValueError('Output must be outside the frozen research tree')
    out.mkdir(parents=True, exist_ok=False)
    ids = [row['mention_id'] for row in mentions]
    docs = np.array([row['document_id'] for row in mentions])
    dev = strict_pairs(common, 'dev', docs)
    if pair_digest(ids, dev) != trained['dev_pair_id_label_sha256']:
        raise ValueError('Dev candidate binding mismatch')
    y = dev['y']
    topic = np.array([mentions[i]['topic_id'] for i in dev['ii']])
    topics, topic_index = np.unique(topic, return_inverse=True)
    import csv
    with (out / 'DEV_CANDIDATE_ORDER.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('index', 'mention_a', 'mention_b', 'topic', 'gold'))
        writer.writerows((index, ids[i], ids[j], topic[index], int(y[index]))
                         for index, (i, j) in enumerate(zip(dev['ii'], dev['jj'], strict=True)))
    sources = np.array([row['image_type'] for row in mentions])
    left, right = sources[dev['ii']], sources[dev['jj']]
    source_masks = {
        'real': (left == 'real') & (right == 'real'),
        'synthetic': (left == 'synthetic') & (right == 'synthetic'),
        'mixed': ((left == 'real') & (right == 'synthetic')) | ((left == 'synthetic') & (right == 'real')),
        'missing': (left == 'missing') | (right == 'missing'),
    }
    pairs = [(ids[i], ids[j]) for i, j in zip(dev['ii'], dev['jj'])]
    gold = {m['mention_id']: m['gold_cluster_id'] for m in mentions if m['split'] == 'dev'}
    full = common.data('dev')
    hs = np.load(common.V2 / 'data/dev_hardness_scores.npy')[docs[full['ii']] != docs[full['jj']]]
    lock = read(common.V2 / 'hardness_lock.json')
    hp = (y == 1) & (hs <= lock['positive_q25'])
    hn = (y == 0) & (hs >= lock['negative_q75'])
    ec = config['evaluation']
    rng = np.random.default_rng(ec['bootstrap_seed'])
    draws = rng.multinomial(len(topics), np.full(len(topics), 1 / len(topics)), ec['bootstrap_draws'])
    per_arm, point = {a: [] for a in config['input']['arms']}, {a: [] for a in config['input']['arms']}
    results = []
    for seed in config['training']['seeds']:
        directory = args.training_output / str(seed)
        selected = directory / 'selected.json'
        if sha(selected) != trained['selected_sha256'][str(seed)]:
            raise ValueError('Score receipt changed since sealing')
        metadata = read(selected)
        if set(metadata) != set(config['input']['arms']):
            raise ValueError(f'Incomplete arms for seed {seed}')
        for arm, values in metadata.items():
            path = directory / f'{arm}.npy'
            if (sha(path) != values['score_sha256'] or
                    sha(directory / f'{arm}.pt') != values['checkpoint_sha256']):
                raise ValueError('Sealed score or checkpoint digest mismatch')
            scores = np.load(path)
            assert scores.shape == y.shape and np.isfinite(scores).all()
            ap = float(average_precision_score(y, scores))
            assert ap == values['best_dev_ap']
            point[arm].append(ap)
            per_arm[arm].append(weighted_ap(y, scores, topic_index, draws, np))
            pt, _ = common.verified.select_threshold(y, scores)
            predicted = common.pair_metrics(y, scores, pt)
            # Explicitly keep the operating point with highest dev recall under the FPR cap.
            fpr, recall, thresholds = roc_curve(y, scores, drop_intermediate=False)
            best = max((i for i, v in enumerate(fpr) if v <= ec['dev_fpr_limit']),
                       key=lambda i: (recall[i], thresholds[i]))
            ct, cluster = max(((float(t), common.cluster_metrics(gold, common.candidate_clusters(
                list(gold), pairs, scores, t))) for t in common.grid(scores, pt)),
                key=lambda item: (item[1]['CoNLL_F1'], item[0]))
            by_topic, loto = {}, {}
            for value in topics:
                for mask, field in ((topic == value, by_topic), (topic != value, loto)):
                    field[str(value)] = float(average_precision_score(y[mask], scores[mask])) if y[mask].sum() else None
            strata = {k: dict(n=int(m.sum()), positive=int(y[m].sum()),
                       ap=float(average_precision_score(y[m], scores[m])) if 0 < y[m].sum() < m.sum() else None)
                      for k, m in source_masks.items()}
            results.append(dict(seed=seed, arm=arm, ap=ap, pair_threshold=pt, f1=predicted['f1'],
                                precision=predicted['precision'], recall=predicted['recall'],
                                dev_fpr_limit=ec['dev_fpr_limit'], fixed_fpr_observed=float(fpr[best]),
                                fixed_fpr_recall=float(recall[best]), fixed_fpr_threshold=float(thresholds[best])
                                if math.isfinite(thresholds[best]) else 'ABOVE_ALL_SCORES',
                                hp_recall=float((scores[hp] >= pt).mean()) if hp.any() else None,
                                hn_fpr=float((scores[hn] >= pt).mean()) if hn.any() else None,
                                strict_cluster_threshold=ct, strict_cluster=cluster,
                                topic_ap=by_topic, leave_one_topic_out_ap=loto, source_strata=strata))
            print(f'Evaluated Dev seed {seed} arm {arm}', flush=True)
    comparisons, distributions = {}, {}
    alpha = ec['family_alpha'] / len(ec['comparisons'])
    for control in ec['comparisons']:
        distribution = np.mean(np.array(per_arm['TV-O']) - np.array(per_arm[control]), axis=0)
        if not np.isfinite(distribution).all():
            raise ValueError('Undefined AP in a paired bootstrap draw; no decision emitted')
        seed_delta = np.array(point['TV-O']) - np.array(point[control])
        distributions[control] = distribution * 100
        comparisons['TV-O minus ' + control] = dict(delta_pp=float(seed_delta.mean()*100),
             per_seed_pp=(seed_delta*100).tolist(),
             ci95_pp=(np.quantile(distribution,[.025,.975])*100).tolist(),
             simultaneous_ci_pp=(np.quantile(distribution,[alpha/2,1-alpha/2])*100).tolist())
    for effect in comparisons.values():
        effect['criterion_met'] = effect['delta_pp'] >= ec['min_effect_pp'] and effect['simultaneous_ci_pp'][0] > 0
    passed = sum(e['criterion_met'] for e in comparisons.values())
    decision = 'GO' if passed == len(comparisons) else 'LIMITED GO' if passed else 'NO-GO'
    arm_summary = {arm: dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)),
                             min=float(np.min(v)), max=float(np.max(v))) for arm, v in point.items()}
    np.savez_compressed(out / 'DEV_PAIRED_TOPIC_BOOTSTRAP.npz', topics=topics, topic_weights=draws,
                        seeds=trained['seeds'], **{f'delta_pp_{arm}': v for arm, v in distributions.items()})
    save(out / 'gate_b_dev_metrics.json', dict(results=results, arm_summary=arm_summary,
         comparisons=comparisons, statistical_decision=decision,
         train_receipt_sha256=sha(args.training_output / 'train_receipt.json'),
         auxiliary_counts={'hard_positive': int(hp.sum()), 'hard_negative': int(hn.sum())},
         topics=topics.tolist(), bootstrap_draws=len(draws), bootstrap_seed=ec['bootstrap_seed'],
         intervals='conditional on the five paired seeds; percentile paired topic bootstrap'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('check-contract', 'check-capacity', 'self-test', 'smoke', 'train', 'evaluate'))
    parser.add_argument('--research', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--approved', type=Path)
    parser.add_argument('--smoke-receipt', type=Path)
    parser.add_argument('--training-output', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=1)
    parser.add_argument('--seed', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config, config_sha = read(args.config), sha(args.config)
    args.research, args.audit = args.research.resolve(strict=True), args.audit.resolve(strict=True)
    assert config['status'] == 'FROZEN_APPROVED' and config['evaluation']['split'] == 'dev'
    if args.seed is not None and (args.phase != 'train' or args.seed not in config['training']['seeds']):
        parser.error('Invalid training worker seed')
    if args.phase in ('smoke','train','evaluate'):
        if not args.approved or not args.output:
            parser.error('Approval receipt and new output directory are required for real-data phases')
        approval_sha = receipt(config_sha, args.config, args.approved, args.phase)
    if args.phase == 'train':
        if not args.smoke_receipt:
            parser.error('Smoke receipt required')
        smoke = read(args.smoke_receipt)
        if (smoke['status'] != 'PASS' or smoke['phase'] != 'smoke' or smoke['config_sha256'] != config_sha or
                smoke['runner_sha256'] != sha(Path(__file__)) or smoke['approval_sha256'] != approval_sha or
                set(smoke['arms']) != set(config['input']['arms'])):
            raise ValueError('Matching successful Smoke Test required')
    if args.phase == 'evaluate' and not args.training_output:
        parser.error('Sealed training-output directory required')
    sys.path.insert(0, str(args.research / 'experiments/multimodal_ecbplus/baseline_gate_v2'))
    import common
    import numpy as np
    if args.phase in ('check-capacity','self-test'):
        import torch
        capacity(config, common, np, torch)
        if args.phase == 'self-test':
            from sklearn.metrics import average_precision_score
            y = np.array([1, 0, 1, 0, 1])
            s = np.array([.9,.9,.4,.3,.1])
            units = np.array([0,0,1,1,2])
            weights = np.array([[1,1,1],[0,2,1],[2,0,0],[1,0,2]])
            expected = [average_precision_score(y, s, sample_weight=row[units]) for row in weights]
            np.testing.assert_allclose(weighted_ap(y,s,units,weights,np), expected, atol=1e-12, rtol=0)
            order = rng_batches(20,42,1,np)
            assert order[2] == rng_batches(20,42,1,np)[2] != rng_batches(20,42,2,np)[2]
            toy = np.random.default_rng(7).random((4, 1541)).astype(np.float32)
            model = common.make_model(6164, 'mlp')
            d = dict(ii=np.array([1,0,2]), jj=np.array([0,3,3]), y=np.array([1,0,1]))
            mirror = dict(ii=d['jj'], jj=d['ii'], y=d['y'])
            mean, scale = common.scaler(toy, None, d, 'text')
            assert np.array_equal(score(model,toy,d,mean,scale,2,common,np,torch),
                                  score(model,toy,mirror,mean,scale,2,common,np,torch))
            print('PASS: exact paired weighted AP vs sklearn with ties, zero-weight topics and reproducible RNG')
        return
    mentions = static_contract(config, args.research, args.audit, common, np)
    if args.phase == 'check-contract':
        return
    if args.phase == 'evaluate':
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=config['training']['threads']):
            evaluate(config, args, config_sha, mentions, common, np)
    else:
        import torch
        if args.seed is None:
            fit(config, args.phase, args, config_sha, mentions, common, np, torch)
        else:
            seed_path = args.output.resolve() / str(args.seed)
            seed_path.mkdir(exist_ok=True)
            with run_lock(seed_path / 'worker.lock'):
                if not (seed_path / 'seed_receipt.json').exists():
                    fit(config, args.phase, args, config_sha, mentions, common, np, torch)


if __name__ == '__main__':
    main()
