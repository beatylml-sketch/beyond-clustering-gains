# Beyond Clustering Gains

Reproduction project for the course paper *Beyond Clustering Gains: A Controlled Study of Visual Evidence in Cross-Document Event Coreference*. Historical Test results are previously observed archived results. Gate B reports only strict cross-document Dev. The preregistered decision is **NO-GO**. Gate B Test remains sealed. This repository provides the first-party source and aggregate reproducibility artifacts for the course paper.

## Verify and plot the aggregate results

```sh
python scripts/verify_release.py
python -m pip install -r requirements.txt
python scripts/plot_results.py --output plots
```

Use Python 3.11. The aggregate plots take data from the checked-in result tables. They can be generated independently of the licensed corpus. Historical results use 93,878 full or 83,127 strict pairs. The 7,788-pair B0 oracle-routed score replay is separate. The 20 Gate B Dev scores correspond to four arms and the paired seeds 42, 123, 2026, 3407 and 5678. AP is a ratio in the raw metric files and percent or percentage points where the column name says so.

## Replay the Dev diagnostic with authorized local input

```sh
python scripts/dev_sensitivity.py --sealed-dev /path/to/local/gate_b_dev_20261216 --output /path/to/diagnostics
```

The replay checks the original manifest, candidate order, unordered mention-pair-and-label digest, topic index, seed and file hashes. It recomputes AP from the selected Dev score vectors without fitting or tuning.

## Original experiment runner

`src/gate_b.py` and `protocol/GATE_B_CONFIG.yaml` are byte-identical to the archived approved runner and configuration. The support tree under `research_code/` preserves the original source layout and file digests. For exact computation, supply an authorized research tree with the paths below and a local audit bundle. Do not reconstruct approval or access the sealed Test data. The runner checks the approval, expected checksums and Smoke Test receipt. The runner’s historical contract has a sealed-file checksum entry for Test. No Test metric, label load, or inference is part of the Dev-only analysis command.

| Local dependency | How to obtain or verify |
|---|---|
| Multimodal ECB+ upstream | Obtain the benchmark through the [upstream instructions](https://github.com/csu-signal/multimodal-coreference/tree/ab70f84949d9b49d72a146eaac470b78036934d5), staying within its and ECB+ data terms. The upstream code is distinct from these local experiments. |
| Frozen protocol and private audit bundle | Use the original study archive for pair arrays, pool index and approvals. Expected hashes and candidate digests are in `protocol/DATA_MANIFEST.json`. These are required inputs rather than files reproduced from aggregate tables. |
| Frozen embeddings and score files | Use the archived E5 and ViT feature blocks in the original layout, selected weights, and the per-seed Dev vectors. Input hashes and asset stamps are in the data manifest. Public model weights alone do not reproduce the exact local feature files or image licensing. |
| Cluster evaluator | Use the COVAL scorer from the original research tree at the path expected by `research_code/experiments/multimodal_ecbplus/src/evaluation.py`. `protocol/EVALUATOR_HASHES.json` records the expected digest. Obtain it under its third-party terms. |

Synthetic capacity and AP checks on the configured environment run without reading experiment labels or scores:

```sh
python src/gate_b.py self-test --research "$RESEARCH" --audit "$AUDIT" --config protocol/GATE_B_CONFIG.yaml
```

The following commands document the original training and Dev evaluation entry points. They require the local approval and matching Smoke Test receipt. The submitted paper was produced entirely from the existing sealed runs. The NO-GO decision remains in force.

```sh
python src/gate_b.py train --research "$RESEARCH" --audit "$AUDIT" --config protocol/GATE_B_CONFIG.yaml --approved "$APPROVAL" --smoke-receipt "$SMOKE_RECEIPT" --output "$TRAINING" --workers 2 --resume
python src/gate_b.py evaluate --research "$RESEARCH" --audit "$AUDIT" --config protocol/GATE_B_CONFIG.yaml --approved "$APPROVAL" --training-output "$TRAINING" --output "$DEV_EVAL"
```

Training exact replay targets Windows and the original CPU dependency versions. Without the original authorized local assets the package reproduces aggregate tables and plots. Per-pair replay is conditional on obtaining the licensed local evidence bundle. The first-party code is released under the [MIT License](LICENSE). Benchmark data and third-party assets have separate terms. See [release scope](RELEASE_REVIEW.md).
