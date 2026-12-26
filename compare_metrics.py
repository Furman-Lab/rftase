"""
Compares the AF3-derived metrics (peptide pLDDT, iPAE, hydrogen bonds) with
RFTASE, on their ability to tell MTO peptides from the rest. Panel A compares
MTO against STO and NON together(non-MTO); panel B against NON alone.

Every peptide was modelled five times, so each metric is first reduced to one
value per peptide by taking that peptide's best model, which is a different
model for each metric. True and false positive rates come from applying each
threshold rule to those values, F1 and balanced accuracy from the same
classifications, and AUC from the full ranking of the scores.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score

TRAIN_SCORES = "data/train_and_nd_af3_structural_scores.txt"
TEST_SCORES = "data/test_af3_structural_scores.txt"
TRAIN_EMB = "data/train_validation_mean_embeddings_labeled.csv"
TEST_EMB = "data/test_mean_embeddings_labeled.csv"

PLDDT_T = 85.7            # peptide pLDDT at or above this counts as a substrate
IPAE_T = 3.3              # interface PAE at or below this counts as a substrate
XRAY = 2.9                # the two hydrogen bonds in the solved complex, PDB 1TN6

HB1, HB2 = "NH_R202B_O3PEP", "NE_Q167A_O4PEP"

HP = dict(
    n_estimators=300,         # number of trees in the forest
    max_depth=5,              # trees are limited to depth 5, to limit overfitting
    min_samples_leaf=10,      # every leaf must hold at least 10 training peptides
    random_state=42,          # fixed seed, so every run gives the same result
    class_weight="balanced",
)


def best_models(path):
    """One row per peptide, each metric taken from that peptide's best model.

    pLDDT: the model with the highest peptide pLDDT.
    iPAE:  the model with the lowest interface PAE.
    HB:    the model whose two key hydrogen bonds are shortest in total; the
           value kept is the worse of its two bonds, since the rule asks that
           both are short enough.
    """
    d = pd.read_csv(path, sep="\t")
    d = d[d["Exp_Result"].isin(["MTO", "STO", "NON"])].copy()
    d["peptide"] = d["peptide"].str.lower().str.strip()
    d["hb_sum"] = d[HB1] + d[HB2]
    d["hb_max"] = d[[HB1, HB2]].max(axis=1)

    hb = d.loc[d.groupby("peptide")["hb_sum"].idxmin()].set_index("peptide")["hb_max"]
    out = d.groupby("peptide").agg(plddt=("pep_plddt", "max"),
                                   ipae=("ipae", "min"),
                                   cls=("Exp_Result", "first"))
    out["hb_max"] = hb
    return out


def rftase_scores():
    """RFTASE probabilities: out-of-fold for the training set, fold model for the test set."""
    tr, te = pd.read_csv(TRAIN_EMB), pd.read_csv(TEST_EMB)
    X = tr.drop(columns=["peptide", "Exp_Result"]).values
    y = np.where(tr["Exp_Result"].isin(["NON", "STO"]), "NON-STO", "MTO")
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=1)

    # Each training peptide is scored by the fold that left it out.
    oof = np.empty(len(y))
    for train_idx, val_idx in skf.split(X, y):
        sc = StandardScaler()
        m = RandomForestClassifier(**HP).fit(sc.fit_transform(X[train_idx]), y[train_idx])
        oof[val_idx] = m.predict_proba(sc.transform(X[val_idx]))[:, list(m.classes_).index("MTO")]

    # The test set is scored by the model left by the final fold, as in the paper.
    for train_idx, _ in skf.split(X, y):
        sc_fold = StandardScaler()
        m_fold = RandomForestClassifier(**HP).fit(sc_fold.fit_transform(X[train_idx]), y[train_idx])
    X_test = te.drop(columns=["peptide", "Exp_Result"]).values
    p = m_fold.predict_proba(sc_fold.transform(X_test))[:, list(m_fold.classes_).index("MTO")]

    return (pd.Series(oof, index=tr["peptide"].str.lower().str.strip()),
            pd.Series(p, index=te["peptide"].str.lower().str.strip()))


af3_train, af3_test = best_models(TRAIN_SCORES), best_models(TEST_SCORES)
rf_train, rf_test = rftase_scores()

# The hydrogen bond cut-off is not fixed in advance: it is the crystallographic
# distance plus one standard deviation of the training MTO distances.
T_HB = XRAY + af3_train.loc[af3_train.cls == "MTO", "hb_max"].std(ddof=1)
print(f"HB cut-off = {XRAY} + 1 SD of the training MTO distances = {T_HB:.2f} A")

rows = []
for panel, keep in [("A. MTO vs non-MTO", ["MTO", "STO", "NON"]),
                    ("B. MTO vs NON", ["MTO", "NON"])]:
    block = {}
    for split, af3, rf in [("TRAIN", af3_train, rf_train), ("TEST", af3_test, rf_test)]:
        d = af3[af3.cls.isin(keep)]
        y = (d.cls == "MTO").astype(int).values
        p = rf.reindex(d.index).values
        # score runs high for MTO, whichever way the metric itself does
        for name, thr, score, called in [
                ("pLDDT", f">{PLDDT_T}", d.plddt.values, (d.plddt >= PLDDT_T).values),
                ("iPAE", f"<{IPAE_T}", -d.ipae.values, (d.ipae <= IPAE_T).values),
                ("HB", f"max<{T_HB:.1f}", -d.hb_max.values, (d.hb_max <= T_HB).values),
                ("RFTASE", "0.50", p, p >= 0.50),
                ("RFTASE", "0.65", p, p >= 0.65)]:
            tp = (called & (y == 1)).sum() / (y == 1).sum()
            fp = (called & (y == 0)).sum() / (y == 0).sum()
            block[(name, thr, split)] = [f"{100*tp:.1f} / {100*fp:.1f}",
                                         f"{f1_score(y, called):.3f}",
                                         f"{balanced_accuracy_score(y, called):.3f}",
                                         f"{roc_auc_score(y, score):.3f}"]
    # one row per metric, TRAIN and TEST side by side, as in the paper
    labels = [(n, t) for (n, t, s) in block if s == "TRAIN"]
    table = pd.DataFrame(
        [block[(n, t, "TRAIN")] + block[(n, t, "TEST")] for n, t in labels],
        index=pd.MultiIndex.from_tuples(labels, names=["", "Threshold"]),
        columns=pd.MultiIndex.from_product([["TRAIN", "TEST"],
                                            ["TP % / FP %", "F1", "Bal Acc", "AUC"]]))
    print(f"\n{panel}")
    print(table.to_string())
    rows.append(table.assign(Panel=panel))

pd.concat(rows).to_csv("data/compare_metrics.csv")
