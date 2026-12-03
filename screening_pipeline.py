#!/usr/bin/env python3
"""
Covalent-first virtual screening - standard workflow
====================================================
A generic implementation of the covalent-first screening strategy described in:

  "Covalent inhibition of UCHL5 by Carabrone boosts immunoproteasome activity
   and sensitizes lung cancer to PD-1 blockade therapy"

Pipeline:
  [1] Library loading & standardisation
  [2] Covalent-warhead annotation (SMARTS)
  [3] Activity classifier (ECFP4 -> gradient boosting)
  [4] Novelty axis + multi-axis lead scoring
  [5] Ranking & shortlisting
  [6] Scaffold-separated cross-validation (analogue-leakage control)

All campaign-specific tuning values (score weights, warhead priors, thresholds,
model settings) live in the CONFIG block below and can be changed freely; the
defaults are generic and work out of the box.

Usage:
  python screening_pipeline.py --library my_library.csv --labels my_training_labels.csv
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

# ======================================================================
# CONFIG - single place for all tuning values; edit to suit your campaign
# ======================================================================
CONFIG = {
    # fingerprint
    "fp_bits": 2048,               # ECFP4 folded size (1024 / 4096 also common)
    "fp_radius": 2,                # Morgan radius (ECFP4 = radius 2)

    # cross-validation
    "cv_folds": 5,
    "seed": 42,                    # any fixed seed; used for splits, sampling, model

    # classifier (stock gradient-boosting settings; tune if you like)
    "model": {
        "max_iter": 300,
        "learning_rate": 0.1,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
    },

    # lead-score weights (sum to 1.0) - a policy choice, re-tune freely
    "weights": {
        "p_active": 0.40,          # classifier probability
        "qed": 0.25,               # drug-likeness
        "size": 0.15,              # lead-like molecular size term
        "novelty": 0.10,           # distance from annotated actives
        "warhead": 0.10,           # electrophile reactivity prior
    },

    # size term: maps MW -> (0.05, 1]; compounds near the lead-like window score high
    "size_window": {"centre": 350.0, "spread": 150.0, "floor": 0.05},

    # novelty: cap on reference set size (random sample, fixed seed)
    "novelty_max_refs": 3000,

    # shortlist cut-off; default = median + IQR of your positive controls
    "threshold": 0.70,
}


# ---------------- covalent warhead SMARTS (extend as needed) ----------------
WARHEAD_PATTERNS = {
    "alpha-methylene-gamma-lactone":  "[CH2]=[C;R]1[C;R](=O)[O;R][#6;R][#6;R]1",
    "alpha-methylene-cyclopentenone": "[CH2]=[C;R]1[C;R](=O)[#6;R][#6;R][#6;R]1",
    "acrylamide_acrylate":            "[#6;H2]=[#6;H1][#6](=O)[#6,#7,#8]",
    "vinyl_sulfone":                  "[#6;H2]=[#6]S(=O)(=O)[#6]",
    "vinyl_nitrile":                  "[#6;H2]=[#6]C#N",
    "quinone":                        "O=[#6]1[#6]=[#6][#6](=O)[#6]=[#6]1",
}
MICHAEL_ACCEPTOR_GENERAL = "[#6;H2]=[#6][#6](=O)[#6,#7,#8]"

# ---------------- electrophile reactivity prior ----------------
# 0-1 scores ordering cysteine-reactive electrophile families by intrinsic
# thiol reactivity (higher = more cysteine-reactive). Adjust per campaign.
WARHEAD_QUALITY = {
    "alpha-methylene-gamma-lactone":  1.0,
    "alpha-methylene-cyclopentenone": 0.9,
    "acrylamide_acrylate":            0.7,
    "vinyl_sulfone":                  0.7,
    "vinyl_nitrile":                  0.7,
    "quinone":                        0.6,
}
WARHEAD_QUALITY_DEFAULT = 0.5


# ----------------------------------------------------------------------
def canonicalize(smi):
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(mol) if mol else None


def ecfp4(smi, bits=None, radius=None):
    bits = bits or CONFIG["fp_bits"]
    radius = radius or CONFIG["fp_radius"]
    mol = Chem.MolFromSmiles(smi)
    fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius, nBits=bits)
    arr = np.zeros((bits,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


# ======================================================================
# [1] LIBRARY LOADING & STANDARDISATION
# ======================================================================
def load_library(path):
    """Read a compound CSV (library_id, smiles); canonicalize; compute MW/QED if absent."""
    lib = pd.read_csv(path)
    lib["canonical"] = lib["smiles"].map(canonicalize)
    lib = lib.dropna(subset=["canonical"]).reset_index(drop=True)
    if "MW" not in lib.columns or "QED" not in lib.columns:
        mols = [Chem.MolFromSmiles(s) for s in lib["canonical"]]
        if "MW" not in lib.columns:
            lib["MW"] = [Descriptors.MolWt(m) if m else np.nan for m in mols]
        if "QED" not in lib.columns:
            lib["QED"] = [rdQED.qed(m) if m else np.nan for m in mols]
    return lib.dropna(subset=["MW", "QED"]).reset_index(drop=True)


# ======================================================================
# [2] COVALENT-WARHEAD ANNOTATION
# ======================================================================
def annotate_warheads(lib):
    """Flag Michael-acceptor / electrophile warheads; record the class name."""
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


# ======================================================================
# [3] ACTIVITY CLASSIFIER
# ======================================================================
def load_labels(labels_path):
    """Read labels CSV (smiles, label); aggregate duplicates by mean (>=0.5 -> 1)."""
    lab = pd.read_csv(labels_path).dropna(subset=["smiles"])
    lab["canonical"] = lab["smiles"].map(canonicalize)
    lab = lab.dropna(subset=["canonical"])
    lab = lab.groupby("canonical")["label"].mean().reset_index()
    lab["label"] = (lab["label"] >= 0.5).astype(int)
    return lab


def _new_model():
    return HistGradientBoostingClassifier(random_state=CONFIG["seed"], **CONFIG["model"])


def train_classifier(lab):
    """Fit classifier on ECFP4; report cross-validated ROC-AUC."""
    pos = lab[lab["label"] == 1]["canonical"].tolist()
    neg = lab[lab["label"] == 0]["canonical"].tolist()
    X = np.zeros((len(pos) + len(neg), CONFIG["fp_bits"]), dtype=np.uint8)
    for i, s in enumerate(pos + neg):
        X[i] = ecfp4(s)
    y = np.array([1] * len(pos) + [0] * len(neg))
    clf = _new_model()
    cv = StratifiedKFold(CONFIG["cv_folds"], shuffle=True, random_state=CONFIG["seed"])
    prob = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, prob)
    clf.fit(X, y)
    return clf, auc, len(pos), len(neg)


# ======================================================================
# [4] NOVELTY + MULTI-AXIS LEAD SCORE
# ======================================================================
def compute_novelty(cov, lab):
    """Novelty = 1 - max Tanimoto(ECFP4) to the annotated actives."""
    refs = lab[lab["label"] == 1]["canonical"].tolist()
    cap = CONFIG["novelty_max_refs"]
    if len(refs) > cap:
        refs = list(np.random.RandomState(CONFIG["seed"]).choice(refs, cap, replace=False))
    ref_fps = np.zeros((len(refs), CONFIG["fp_bits"]), dtype=np.float32)
    for j, s in enumerate(refs):
        ref_fps[j] = ecfp4(s)
    cov_fps = np.zeros((len(cov), CONFIG["fp_bits"]), dtype=np.float32)
    for i, s in enumerate(cov["canonical"]):
        cov_fps[i] = ecfp4(s)
    inter = cov_fps @ ref_fps.T
    tan = inter / (cov_fps.sum(1, keepdims=True) + ref_fps.sum(1, keepdims=True).T - inter + 1e-12)
    return 1.0 - tan.max(1)


def size_term(mw):
    """Lead-like size window -> (floor, 1]."""
    w = CONFIG["size_window"]
    z = np.abs(mw - w["centre"]) / w["spread"]
    return np.clip(1.0 - z, w["floor"], 1.0)


def score_candidates(cov, clf, lab):
    """Geometric mean of five normalized axes."""
    X = np.zeros((len(cov), CONFIG["fp_bits"]), dtype=np.uint8)
    for i, s in enumerate(cov["canonical"]):
        X[i] = ecfp4(s)
    p_active = clf.predict_proba(X.astype(np.float32))[:, 1]
    novelty = compute_novelty(cov, lab)
    wq = cov["warhead_class"].map(WARHEAD_QUALITY).fillna(WARHEAD_QUALITY_DEFAULT).values
    qed = cov["QED"].clip(0, 1).values
    size = size_term(cov["MW"].values)
    w = CONFIG["weights"]
    score = ((p_active ** w["p_active"]) * (qed ** w["qed"]) * (size ** w["size"])
             * (novelty ** w["novelty"]) * (wq ** w["warhead"]))
    out = cov.copy()
    out["p_active"], out["novelty"], out["warhead_quality"], out["lead_score"] = p_active, novelty, wq, score
    return out.sort_values("lead_score", ascending=False).reset_index(drop=True)


# ======================================================================
# [6] SCAFFOLD-SEPARATED CROSS-VALIDATION
# ======================================================================
def murcko_scaffold(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except ValueError:
        return None


def scaffold_cv(lab, n_folds=None):
    """GroupKFold over Bemis-Murcko scaffolds: no scaffold in both train & test."""
    n_folds = n_folds or CONFIG["cv_folds"]
    lab = lab.copy()
    lab["scaffold"] = lab["canonical"].map(murcko_scaffold)
    lab = lab.dropna(subset=["scaffold"]).reset_index(drop=True)
    print(f"  molecules: {len(lab)}  unique scaffolds: {lab['scaffold'].nunique()}")

    X = np.zeros((len(lab), CONFIG["fp_bits"]), dtype=np.uint8)
    for i, s in enumerate(lab["canonical"]):
        X[i] = ecfp4(s)
    y = lab["label"].values
    groups = lab["scaffold"].values

    gkf = GroupKFold(n_splits=n_folds)
    aucs = []
    for k, (tr, te) in enumerate(gkf.split(X, y, groups), 1):
        assert not (set(groups[tr]) & set(groups[te])), "scaffold leakage!"
        clf = _new_model()
        clf.fit(X[tr], y[tr])
        prob = clf.predict_proba(X[te])[:, 1]
        try:
            auc = roc_auc_score(y[te], prob)
        except ValueError:
            auc = float("nan")   # single-class fold (tiny datasets only)
        aucs.append(auc)
        msg = f"  fold {k}/{n_folds}: test n={len(te)}  ROC-AUC={auc:.4f}"
        print(msg if not np.isnan(auc) else msg + " (single-class fold)")
    valid = [a for a in aucs if not np.isnan(auc)]
    return {
        "method": "Bemis-Murcko scaffold-separated GroupKFold",
        "n_folds": n_folds,
        "fold_aucs": [round(a, 4) for a in aucs],
        "mean_auc": round(float(np.mean(valid)), 4) if valid else None,
        "std_auc": round(float(np.std(valid)), 4) if valid else None,
    }


# ======================================================================
# MAIN
# ======================================================================
def main():
    ap = argparse.ArgumentParser(description="Covalent-first virtual screening pipeline")
    ap.add_argument("--library", default="my_library.csv", help="compound CSV (library_id, smiles)")
    ap.add_argument("--labels", default="my_training_labels.csv", help="labels CSV (smiles, label)")
    ap.add_argument("--threshold", type=float, default=CONFIG["threshold"])
    ap.add_argument("--skip-scaffold-cv", action="store_true")
    args = ap.parse_args()

    lib = load_library(args.library)
    print(f"[1] library: {len(lib)} compounds")
    cov = annotate_warheads(lib)
    print(f"[2] covalent candidates: {len(cov)}")
    lab = load_labels(args.labels)
    clf, auc, n_pos, n_neg = train_classifier(lab)
    print(f"[3] classifier CV ROC-AUC: {auc:.4f}  (pos={n_pos}, neg={n_neg})")
    ranked = score_candidates(cov, clf, lab)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    ranked.to_csv("ranked_candidates.csv", index=False)
    ranked.head(10).to_csv("top10_shortlist.csv", index=False)
    hits = ranked[ranked["lead_score"] >= args.threshold]
    print(f"[4] {len(hits)} candidates above threshold {args.threshold}")

    summary = {
        "library_size": len(lib),
        "covalent_candidates": len(cov),
        "classifier_cv_roc_auc": round(float(auc), 4),
        "training_positive": n_pos,
        "training_negative": n_neg,
        "threshold": args.threshold,
        "high_scoring": int(len(hits)),
    }
    if not args.skip_scaffold_cv:
        print("[5] scaffold-separated CV:")
        summary["scaffold_cv"] = scaffold_cv(lab)
        json.dump(summary["scaffold_cv"], open("scaffold_cv_results.json", "w"), indent=2)
    json.dump(summary, open("screening_summary.json", "w"), indent=2)
    print("[done] outputs: ranked_candidates.csv / top10_shortlist.csv / screening_summary.json"
          + (" / scaffold_cv_results.json" if not args.skip_scaffold_cv else ""))


if __name__ == "__main__":
    main()
