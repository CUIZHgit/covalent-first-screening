# Covalent-First Virtual Screening Pipeline

A single-file screening pipeline for discovering immunomodulatory covalent natural products, from the study *"Covalent inhibition of UCHL5 by Carabrone boosts immunoproteasome activity and sensitizes lung cancer to PD-1 blockade therapy"*.

The cascade: **warhead annotation → immunomodulatory-activity classifier → novelty → multi-axis lead scoring → ranked shortlist**, plus Bemis–Murcko scaffold-separated cross-validation of the classifier.

## Quick start

```bash
conda env create -f environment.yml
conda activate chemo
python screening_pipeline.py --library my_library.csv --labels my_training_labels.csv
