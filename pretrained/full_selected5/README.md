# Pretrained GiG Full: five selected seeds × five folds

This bundle contains the **25 original Full checkpoints used for the RNA-weighted downstream network analysis**. Files are unchanged from the archived training outputs. This is a collection of fold models, not a single model trained on the whole cohort.

The seeds are `2026`, `1214932956`, `1011054569`, `2675655364`, and `3324564229`. They were selected after inspecting validation results; do not describe them as a prospectively fixed independent test set. The historical `test` split is a validation fold used for checkpoint selection.

## Contents

| Path | Purpose |
|---|---|
| `seed_*/fold_*/rule_balanced_guard.pt` | 25 checkpoints selected with the `balanced_guard` rule |
| `manifest.json` | Relative checkpoint paths, seed, fold, epoch, byte count and SHA256; accepted by the network exporter |
| `model_config.json` | Shared exact configuration, identical to `../../configs/full.json` |
| `input_schema/` | Ordered genes, channels, phenotype features, phenotype-bin nodes and original directed gene-edge rows |
| `preprocessing/fold_*/` | Original training-fitted gene and phenotype preprocessing parameters for each fold |
| `provenance.json` | Source code version, selection context and verification scope |
| `SHA256SUMS` | Integrity checks for all other bundle files |

The checkpoints include `model_state`, model configuration, fold/seed/epoch, class weights, validation metric metadata, data signature and reproducibility/graph metadata. They are not optimizer-resume snapshots. No separate performance tables or search results are included.

## Check download integrity

From this directory:

```bash
sha256sum -c SHA256SUMS
```

## Load an original fold model

Install the repository's documented environment first. Run the following from the repository root, supplying the **original prepared data** obtained through the appropriate data-access process:

```python
from runtime import load_run

model, checkpoint, validation_data = load_run(
    "pretrained/full_selected5/seed_2026/fold_01/rule_balanced_guard.pt",
    data_root="/path/to/original_prepared_data",
    device="cpu",
)
```

`load_run` verifies the original data signature and effective patient graph before loading the model. Do not disable these checks or edit signatures to make a different dataset pass. Rebuilding folds or rewriting provenance files can change the signature even when array dimensions match.

For inspection of model parameters without patient data, use the existing architecture builder:

```python
import torch
from runtime import build_model

checkpoint = torch.load(
    "pretrained/full_selected5/seed_2026/fold_01/rule_balanced_guard.pt",
    map_location="cpu", weights_only=True,
)
model = build_model(checkpoint["model_config"], num_gene_node=1390, device="cpu")
model.load_state_dict(checkpoint["model_state"], strict=True)
model.eval()
```

This second example loads weights only; it does not validate or construct a prediction dataset.

## Input and preprocessing contract

- Use the exact 1,390-gene order in `input_schema/genes.csv`. Each gene has six channels in `channels.csv`: RNA, core promoter, proximal promoter, distal promoter, upstream and downstream methylation.
- Construct `[subjects, genes, channels]`, then flatten in C order. Do **not** concatenate six complete modality blocks and reshape directly into gene nodes.
- Follow the 42-feature phenotype order. The saved phenotype parameters cover the 40 continuous columns; append the two sex one-hot columns unchanged.
- Each checkpoint must use its own fold's preprocessing parameters. These parameters are shared by the five seeds of that fold. They contain training-fitted mean, minimum, maximum, constant-feature mask, and q10/q90 values. Use the existing `transform_numeric` and `bin_numeric` functions in `processed_data/scripts/preprocessing.py`: fill missing values, apply training min/max, set training-constant features to zero, and do not refit or clip validation values. Clinical bins use training-imputed q10/q90 thresholds.
- RNA inputs inherit the original upstream residualization. The included scaling parameters do not reproduce that upstream transformation from raw RNA counts.
- `gene_edges.csv` preserves edge row order and direction. Map symbols through `genes.csv`. Patient graphs must use the documented feature-bin schema and the checkpoint's `patient_category_bidirectional` policy; the existing runtime applies this policy.
- Class indices are `0=T2D`, `1=PreT2D`, `2=No-T2D`.

Participant-level features, labels, identifiers, fold membership, predictions and raw omics are not included. Consequently, this bundle alone cannot reproduce the original predictions or downstream networks. Predictions also depend on the other patients in the same patient graph; independent single-patient deployment is not established by this release.

## Export the original downstream networks

With the original prepared data and separately supplied p-value annotations, run from the repository root:

```bash
python analysis_scripts/export_network.py \
  --manifest pretrained/full_selected5/manifest.json \
  --data-root /path/to/original_prepared_data \
  --pvalues /path/to/annotations \
  --output runs/full_selected5_network \
  --device cpu
```

The exporter averages scores/edge weights across folds and seeds; it does not average model parameters. See the main README for the signed-RNA scoring definition and interpretation limits. On a Slurm cluster, run model loading, inference and export on an allocated compute node.

## Publication verification

All 25 files match the original downstream checkpoint SHA256 values. The shared model configuration matches the published Full configuration, and supporting schema/preprocessing files are exact copies. Previously verified downstream exports used these checkpoint files. No new model forward pass was run for this file-only publication.
