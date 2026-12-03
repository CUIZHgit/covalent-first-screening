# Covalent-First Virtual Screening Pipeline

A single-file pipeline for discovering immunomodulatory covalent natural products, from the study *"Covalent inhibition of UCHL5 by Carabrone boosts immunoproteasome activity and sensitizes lung cancer to PD-1 blockade therapy"*.

**Cascade**: warhead annotation -> activity classifier -> novelty -> multi-axis lead scoring -> ranked shortlist, plus Bemis-Murcko scaffold-separated cross-validation.

## Quick start

```bash
conda env create -f environment.yml
conda activate chemo
python screening_pipeline.py --library data/screening_library.csv --labels data/training_labels.csv
```

**Inputs** — library CSV (`library_id, smiles`; MW/QED auto-computed if absent) and labels CSV (`smiles, label`). The shipped `data/` contains the published screen's actual files: the 35,000-compound natural-product library, 15,446 ChEMBL-derived labels (positives: pChEMBL >= 6 against a 67-target immunomodulatory panel; negatives: 34-target non-immune panel), and the 22 natural-product seeds.

**Outputs** — `ranked_candidates.csv`, `top10_shortlist.csv`, `screening_summary.json`, `scaffold_cv_results.json` (CV step skippable with `--skip-scaffold-cv`).

## Validation

| Metric | Value |
|---|---|
| Classifier ROC-AUC (stratified 5-fold CV) | 0.995 |
| Classifier ROC-AUC (**scaffold-separated** 5-fold CV) | **0.982 +/- 0.004** |

The small drop (0.995 -> 0.982) shows the classifier is not driven by analogue leakage: activity remains predictable for scaffolds unseen in training.

## Lead score

```
lead_score = P(active)^0.40 x QED^0.25 x SizeTerm^0.15 x Novelty^0.10 x WarheadQuality^0.10
```

A geometric mean of five normalized axes (details in `screening_pipeline.py` CONFIG block; all hyperparameters and the global seed are explicit). Tune weights and `--threshold` freely for your own campaign.

## Reference

Zhao Cui, et al. *Covalent inhibition of UCHL5 by Carabrone boosts immunoproteasome activity and sensitizes lung cancer to PD-1 blockade therapy.* Journal of Translational Internal Medicine (under revision).
