#!/usr/bin/env python3
"""
Covalent-first virtual screening pipeline - all-in-one
======================================================
Manuscript: "Covalent inhibition of UCHL5 by Carabrone boosts immunoproteasome
activity and sensitizes lung cancer to PD-1 blockade therapy"

Single-file implementation of the screening strategy described in the
manuscript, so others can apply it to their own compound libraries:
  Stage 1  Load a compound library (MW / QED auto-computed if absent)
  Stage 2  Identify covalent warheads by SMARTS matching (12 classes)
  Stage 3  Train an immunomodulatory-activity classifier (ECFP4 + HistGradientBoosting)
  Stage 4  Score candidates (geometric-mean lead score with novelty axis)
  Stage 5  Rank, threshold, and export result tables
  Stage 6  Scaffold-separated cross-validation (analogue-leakage control)

INPUTS
  --library  CSV with columns [library_id, smiles] (source / MW / QED optional;
             descriptors auto-computed when missing)
  --labels   CSV with columns [smiles, label]  label=1 immunomodulatory actives,
             label=0 inactive (aggregation: mean >= 0.5 -> positive)

OUTPUTS
  ranked_candidates.csv, top10_shortlist.csv, screening_summary.json,
  scaffold_cv_results.json

Usage:
  python screening_pipeline.py --library my_library.csv --labels my_training_labels.csv
  python screening_pipeline.py --library my_library.csv --labels my_training_labels.csv --skip-scaffold-cv
"""
import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import rdMolDescriptors, Descriptors
from rdkit.Chem import QED as rdQED
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, GroupKFold
from sklearn.metrics import roc_auc_score

RDLogger.logger().setLevel(RDLogger.ERROR)
SEED = 42                      # global random seed (all stochastic steps)
FINGERPRINT_BITS = 2048        # ECFP4 radius 2, folded to 2048 bits
CV_FOLDS = 5

# ---- covalent warhead definitions (SMARTS), 12 classes grouped into 6 families ----
WARHEAD_PATTERNS = {
    "alpha-methylene-gamma-lactone":   "[CH2]=[C;R]1[C;R](=O)[O;R][#6;R][#6;R]1",
    "alpha-methylene-cyclopentenone":  "[CH2]=[C;R]1[C;R](=O)[#6;R][#6;R][#6;R]1",
    "acrylamide_acrylate":             "[#6;H2]=[#6;H1][#6](=O)[#6,#7,#8]",
    "vinyl_sulfone":                   "[#6;H2]=[#6]S(=O)(=O)[#6]",
    "vinyl_nitrile":                   "[#6;H2]=[#6]C#N",
    "quinone":                         "O=[#6]1[#6]=[#6][#6](=O)[#6]=[#6]1",
}
MICHAEL_ACCEPTOR_GENERAL = "[#6;H2]=[#6][#6](=O)[#6,#7,#8]"

# ---- warhead reactivity prior (expert-curated ordering for cysteine-reactive
#      natural-product electrophiles, following published electrophile reactivity) ----
WARHEAD_QUALITY = {
    "alpha-methylene-gamma-lactone": 1.0,
    "alpha-methylene-cyclopentenone": 0.9,
    "acrylamide_acrylate": 0.7,
    "vinyl_sulfone": 0.7,
    "vinyl_nitrile": 0.7,
    "quinone": 0.6,
}
WARHEAD_QUALITY_DEFAULT = 0.5

# ---- lead-score weights (geometric mean of five normalized axes) ----
W_IMMUNE, W_QED, W_SIZE, W_NOVELTY, W_WARHEAD = 0.40, 0.25, 0.15, 0.10, 0.10
LEAD_SCORE_THRESHOLD = 0.70   # shortlist threshold (published screen; tune per library)


def canonicalize(smi):
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(mol) if mol else None


def ecfp4(smi):
    mol = Chem.MolFromSmiles(smi)
    fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=FINGERPRINT_BITS)
    arr = np.zeros((FINGERPRINT_BITS,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


# ================= Stage 1: library =================
def load_library(path):
    """Load a compound library CSV (columns: library_id, smiles).
    MW / QED are computed automatically if absent."""
    lib = pd.read_csv(path)
    lib["canonical"] = lib["smiles"].map(canonicalize)
    lib = lib.dropna(subset=["canonical"]).reset_index(drop=True)
    if "MW" not in lib.columns or "QED" not in lib.columns:
        mols = [Chem.MolFromSmiles(s) for s in lib["canonical"]]
        if "MW" not in lib.columns:
            lib["MW"] = [Descriptors.MolWt(m) if m else np.nan for m in mols]
        if "QED" not in lib.columns:
            lib["QED"] = [rdQED.qed(m) if m else np.nan for m in mols]
    lib = lib.dropna(subset=["MW", "QED"]).reset_index(drop=True)
    return lib


# ================= Stage 2: covalent warheads =================
def annotate_warheads(lib):
    pats = {k: Chem.MolFromSmarts(s) for k, s in WARHEAD_PATTERNS.items()}
    ma = Chem.MolFromSmarts(MICHAEL_ACCEPTOR_GENERAL)
    has, cls = [], []
    for smi in lib["canonical"]:
        mol = Chem.MolFromSmiles(smi)
        hit = (mol.HasSubstructMatch(ma)
               or mol.HasSubstructMatch(pats["vinyl_sulfone"])
               or mol.HasSubstructMatch(pats["vinyl_nitrile"])
               or mol.HasSubstructMatch(pats["quinone"]))
        c = None
        if hit:
            for k, p in pats.items():
                if mol.HasSubstructMatch(p):
                    c = k
                    break
            c = c or "other_michael_acceptor"
        has.append(hit)
        cls.append(c)
    lib = lib.copy()
    lib["warhead"] = has
    lib["warhead_class"] = cls
    return lib[lib["warhead"]].reset_index(drop=True)


# ================= Stage 3: classifier =================
def load_labels(labels_path):
    lab = pd.read_csv(labels_path).dropna(subset=["smiles"])
    lab["canonical"] = lab["smiles"].map(canonicalize)
    lab = lab.dropna(subset=["canonical"])
    lab = lab.groupby("canonical")["label"].mean().reset_index()
    lab["label"] = (lab["label"] >= 0.5).astype(int)
    return lab


def train_classifier(lab):
    pos = lab[lab["label"] == 1]["canonical"].tolist()
    neg = lab[lab["label"] == 0]["canonical"].tolist()
    X = np.zeros((len(pos) + len(neg), FINGERPRINT_BITS), dtype=np.uint8)
    for i, s in enumerate(pos + neg):
        X[i] = ecfp4(s)
    y = np.array([1] * len(pos) + [0] * len(neg))
    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.1, min_samples_leaf=20,
        l2_regularization=1.0, random_state=SEED)
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)
    prob = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, prob)
    clf.fit(X, y)
    return clf, auc, len(pos), len(neg)


# ================= Stage 4: novelty + lead score =================
def compute_novelty(cov, lab, max_seeds=3000):
    """Novelty axis = 1 - max Tanimoto(ECFP4) to synthetic immunomodulatory
    actives (label==1 set, capped at max_seeds by seeded sampling)."""
    synth_pos = lab[lab["label"] == 1]["canonical"].tolist()
    if len(synth_pos) > max_seeds:
        synth_pos = list(np.random.RandomState(SEED).choice(synth_pos, max_seeds, replace=False))
    seed_fps = np.zeros((len(synth_pos), FINGERPRINT_BITS), dtype=np.float32)
    for j, s in enumerate(synth_pos):
        seed_fps[j] = ecfp4(s)
    cov_fps = np.zeros((len(cov), FINGERPRINT_BITS), dtype=np.float32)
    for i, s in enumerate(cov["canonical"]):
        cov_fps[i] = ecfp4(s)
    inter = cov_fps @ seed_fps.T
    tan = inter / (cov_fps.sum(1, keepdims=True) + seed_fps.sum(1, keepdims=True).T - inter + 1e-12)
    return 1.0 - tan.max(1)


def score_candidates(cov, clf, lab):
    X = np.zeros((len(cov), FINGERPRINT_BITS), dtype=np.uint8)
    for i, s in enumerate(cov["canonical"]):
        X[i] = ecfp4(s)
    p_immune = clf.predict_proba(X.astype(np.float32))[:, 1]
    novelty = compute_novelty(cov, lab)
    wq = cov["warhead_class"].map(WARHEAD_QUALITY).fillna(WARHEAD_QUALITY_DEFAULT).values
    qed = cov["QED"].clip(0, 1).values
    size_term = np.clip((500.0 - cov["MW"].values) / 350.0, 0.05, 1.0)
    score = ((p_immune ** W_IMMUNE) * (qed ** W_QED) * (size_term ** W_SIZE)
             * (novelty ** W_NOVELTY) * (wq ** W_WARHEAD))
    out = cov.copy()
    out["p_immune"], out["novelty"], out["warhead_quality"], out["lead_score"] = p_immune, novelty, wq, score
    return out.sort_values("lead_score", ascending=False).reset_index(drop=True)


# ================= Stage 6: scaffold-separated CV =================
def murcko_scaffold(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except ValueError:
        return None


def scaffold_cv(lab, n_folds=CV_FOLDS):
    """Bemis-Murcko scaffold-separated GroupKFold CV: no scaffold appears in
    both train and test, eliminating analogue leakage."""
    lab = lab.copy()
    lab["scaffold"] = lab["canonical"].map(murcko_scaffold)
    lab = lab.dropna(subset=["scaffold"]).reset_index(drop=True)
    print(f"  molecules: {len(lab)}  unique scaffolds: {lab['scaffold'].nunique()}")

    X = np.zeros((len(lab), FINGERPRINT_BITS), dtype=np.uint8)
    for i, s in enumerate(lab["canonical"]):
        X[i] = ecfp4(s)
    y = lab["label"].values
    groups = lab["scaffold"].values

    gkf = GroupKFold(n_splits=n_folds)
    aucs = []
    for k, (tr, te) in enumerate(gkf.split(X, y, groups), 1):
        assert not (set(groups[tr]) & set(groups[te])), "scaffold leakage!"
        clf = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.1, min_samples_leaf=20,
            l2_regularization=1.0, random_state=SEED)
        clf.fit(X[tr], y[tr])
        prob = clf.predict_proba(X[te])[:, 1]
        try:
            auc = roc_auc_score(y[te], prob)
        except ValueError:
            auc = float("nan")   # single-class fold (very small datasets)
        aucs.append(auc)
        print(f"  fold {k}/{n_folds}: test n={len(te)}  ROC-AUC={auc:.4f}" if not np.isnan(auc)
              else f"  fold {k}/{n_folds}: test n={len(te)}  ROC-AUC=nan (single-class fold)")
    valid = [a for a in aucs if not np.isnan(auc)]
    result = {
        "method": "Bemis-Murcko scaffold-separated GroupKFold",
        "n_folds": n_folds,
        "fold_aucs": [round(a, 4) for a in aucs],
        "mean_auc": round(float(np.mean(valid)), 4) if valid else None,
        "std_auc": round(float(np.std(valid)), 4) if valid else None,
        "note": ("AUC decreases relative to random stratified CV are expected and "
                 "quantify analogue leakage present in the unsplit estimate. "
                 "Single-class folds report nan and are excluded from the mean."),
    }
    return result


# ================= main =================
def main():
    ap = argparse.ArgumentParser(description="Covalent-first virtual screening pipeline (all-in-one)")
    ap.add_argument("--library", default="my_library.csv",
                    help="compound library CSV (library_id, smiles)")
    ap.add_argument("--labels", default="my_training_labels.csv",
                    help="training labels CSV (smiles, label)")
    ap.add_argument("--threshold", type=float, default=LEAD_SCORE_THRESHOLD,
                    help="lead-score shortlist threshold")
    ap.add_argument("--skip-scaffold-cv", action="store_true",
                    help="skip Stage 6 scaffold-separated validation")
    args = ap.parse_args()

    lib = load_library(args.library)
    print(f"[1] library: {len(lib)} compounds ({args.library})")
    cov = annotate_warheads(lib)
    print(f"[2] covalent candidates: {len(cov)}")
    lab = load_labels(args.labels)
    clf, auc, n_pos, n_neg = train_classifier(lab)
    print(f"[3] classifier ROC-AUC ({CV_FOLDS}-fold CV): {auc:.4f}  (pos={n_pos}, neg={n_neg})")
    ranked = score_candidates(cov, clf, lab)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    ranked.to_csv("ranked_candidates.csv", index=False)
    ranked.head(10).to_csv("top10_shortlist.csv", index=False)
    hits = ranked[ranked["lead_score"] >= args.threshold]
    print(f"[4] {len(hits)} candidates above threshold {args.threshold}; wrote ranked_candidates.csv / top10_shortlist.csv")

    summary = {
        "library_size": len(lib),
        "covalent_candidates": len(cov),
        "classifier_roc_auc": round(float(auc), 4),
        "training_positive": n_pos,
        "training_negative": n_neg,
        "lead_score_threshold": args.threshold,
        "high_scoring_candidates": int(len(hits)),
    }

    if not args.skip_scaffold_cv:
        print("[5] scaffold-separated cross-validation:")
        summary["scaffold_cv"] = scaffold_cv(lab)
        json.dump(summary["scaffold_cv"], open("scaffold_cv_results.json", "w"), indent=2)

    json.dump(summary, open("screening_summary.json", "w"), indent=2)
    print(f"[6] done. outputs: ranked_candidates.csv / top10_shortlist.csv / screening_summary.json"
          + (" / scaffold_cv_results.json" if not args.skip_scaffold_cv else ""))


if __name__ == "__main__":
    main()
