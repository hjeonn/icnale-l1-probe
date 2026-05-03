import os
import subprocess
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score


PRIMARY_L1 = ["KOR", "JPN", "CHN", "THA"]

VERBAL_ERROR_RULES = [
    "AGREEMENT_SENT",
    "EN_SUBJECT_VERB_AGREEMENT",
    "HE_VERB_AGR",
    "VERB_TENSE",
    "MISSING_VERB",
]


def annotate_verbal_errors(texts, rules=None):
    try:
        import language_tool_python
        tool = language_tool_python.LanguageTool("en-US")
    except ImportError:
        print("[WARN] language_tool_python not installed. "
              "Install with: pip install language_tool_python")
        return [0] * len(texts)

    counts = []
    for text in texts:
        matches = tool.check(text)
        if rules:
            matches = [m for m in matches if m.ruleId in rules]
        counts.append(len(matches))
    return counts


def fit_logreg(X_train, y_train):
    clf = LogisticRegression(max_iter=1000, C=1.0,
                             multi_class="multinomial", solver="lbfgs")
    clf.fit(X_train, y_train)
    return clf


def probe_at_layer(hidden_states, labels, layer, n_splits=5, random_state=42):
    le = LabelEncoder()
    y = le.fit_transform(labels)
    X = hidden_states[:, layer, :]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    all_preds, all_trues = [], []
    for tr, te in skf.split(X, y):
        clf = fit_logreg(X[tr], y[tr])
        all_preds.extend(clf.predict(X[te]))
        all_trues.extend(y[te])
    return np.array(all_preds), np.array(all_trues), le


def bootstrap_f1_diff(y_true_a, y_pred_a, y_true_b, y_pred_b,
                      label_index, n_boot=5000, random_state=42):
    rng = np.random.default_rng(random_state)
    y_true_a, y_pred_a = np.asarray(y_true_a), np.asarray(y_pred_a)
    y_true_b, y_pred_b = np.asarray(y_true_b), np.asarray(y_pred_b)
    labels_sorted = np.unique(np.concatenate([y_true_a, y_true_b]))

    def _score(yt, yp):
        vals = f1_score(yt, yp, labels=labels_sorted, average=None, zero_division=0)
        return vals[label_index]

    diffs = []
    for _ in range(n_boot):
        ia = rng.integers(0, len(y_true_a), len(y_true_a))
        ib = rng.integers(0, len(y_true_b), len(y_true_b))
        diffs.append(_score(y_true_a[ia], y_pred_a[ia]) -
                     _score(y_true_b[ib], y_pred_b[ib]))
    diffs = np.asarray(diffs)
    p = float(min(2 * min((diffs >= 0).mean(), (diffs <= 0).mean()), 1.0))
    return {
        "mean_diff": float(diffs.mean()),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "p_value": p,
    }


def main():
    os.makedirs("data", exist_ok=True)

    labels_all = np.load("data/labels_v2.npy", allow_pickle=True).tolist()
    df_primary = pd.read_csv("data/df_primary_v2.csv")

    mask = np.array([l in PRIMARY_L1 for l in labels_all])
    labels_learner = [l for l in labels_all if l in PRIMARY_L1]
    df_learner = df_primary[mask].reset_index(drop=True)

    if "verbal_error_count" not in df_learner.columns:
        print("Annotating verbal errors...")
        df_learner["verbal_error_count"] = annotate_verbal_errors(
            df_learner["text"].tolist(), rules=VERBAL_ERROR_RULES
        )
        df_learner.to_csv("data/df_learner_annotated.csv", index=False)
    else:
        print("Using existing verbal_error_count column.")

    df_learner["verbal_error_high"] = df_learner["verbal_error_count"] > 0
    high_idx = df_learner[df_learner["verbal_error_high"]].index.tolist()
    low_idx = df_learner[~df_learner["verbal_error_high"]].index.tolist()

    print(f"\nHigh subgroup: n={len(high_idx)}")
    print(f"Low subgroup:  n={len(low_idx)}")

    model_configs = [
        ("mBERT",       np.load("data/mbert_hidden_states_v2.npy")[mask],    6),
        ("XLM-R",       np.load("data/xlmr_hidden_states_v2.npy")[mask],    12),
        ("mDeBERTa-v3", np.load("data/mdeberta_hidden_states_v2.npy")[mask], 11),
    ]

    rows = []
    for model_name, hs, peak in model_configs:
        hs_high = hs[high_idx]
        hs_low = hs[low_idx]
        labs_high = [labels_learner[i] for i in high_idx]
        labs_low = [labels_learner[i] for i in low_idx]

        preds_high, trues_high, le = probe_at_layer(hs_high, labs_high, peak)
        preds_low, trues_low, _  = probe_at_layer(hs_low, labs_low, peak)

        f1_high = f1_score(trues_high, preds_high, average=None, zero_division=0)
        f1_low = f1_score(trues_low, preds_low, average=None, zero_division=0)

        for i, l1 in enumerate(le.classes_):
            rows.append({
                "model": model_name,
                "peak_layer": peak,
                "l1": l1,
                "f1_high": round(float(f1_high[i]), 4),
                "f1_low": round(float(f1_low[i]), 4),
                "delta": round(float(f1_high[i] - f1_low[i]), 4),
            })

        tha_idx = list(le.classes_).index("THA")
        boot = bootstrap_f1_diff(
            trues_high, preds_high,
            trues_low, preds_low,
            label_index=tha_idx,
        )
        print(f"\n{model_name} THA F1 diff (High - Low): "
              f"{boot['mean_diff']:.4f} "
              f"95% CI [{boot['ci_low']:.4f}, {boot['ci_high']:.4f}] "
              f"p={boot['p_value']:.4f}")

    df_subgroup = pd.DataFrame(rows)
    df_subgroup.to_csv("data/subgroup_results.csv", index=False)
    print("\n=== Subgroup Results ===")
    print(df_subgroup.to_string(index=False))


if __name__ == "__main__":
    main()
