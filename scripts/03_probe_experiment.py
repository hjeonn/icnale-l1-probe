import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, f1_score,
    confusion_matrix, classification_report,
)
from sklearn.utils import shuffle as sk_shuffle


PRIMARY_L1 = ["KOR", "JPN", "CHN", "THA"]


def fit_logreg(X_train, y_train):
    clf = LogisticRegression(max_iter=1000, C=1.0,
                             multi_class="multinomial", solver="lbfgs")
    clf.fit(X_train, y_train)
    return clf


def run_probe(hidden_states, labels, n_splits=5, random_state=42):
    le = LabelEncoder()
    y = le.fit_transform(labels)
    chance = 1 / len(le.classes_)
    print(f"  Classes: {list(le.classes_)}  Chance: {chance:.4f}")

    rows = []
    for layer in range(hidden_states.shape[1]):
        X = hidden_states[:, layer, :]
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        accs, f1s = [], []
        for tr, te in skf.split(X, y):
            clf = fit_logreg(X[tr], y[tr])
            pred = clf.predict(X[te])
            accs.append(accuracy_score(y[te], pred))
            f1s.append(f1_score(y[te], pred, average="macro"))
        rows.append({
            "layer": layer,
            "accuracy": np.mean(accs),
            "accuracy_std": np.std(accs),
            "f1_macro": np.mean(f1s),
        })
        print(f"  Layer {layer:2d}: acc={np.mean(accs):.4f} ± {np.std(accs):.4f}")
    return pd.DataFrame(rows), le


def probe_at_layer(hidden_states, labels, layer, n_splits=5, random_state=42):
    le = LabelEncoder()
    y = le.fit_transform(labels)
    X = hidden_states[:, layer, :]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    accs, all_preds, all_trues = [], [], []
    for tr, te in skf.split(X, y):
        clf = fit_logreg(X[tr], y[tr])
        pred = clf.predict(X[te])
        accs.append(accuracy_score(y[te], pred))
        all_preds.extend(pred)
        all_trues.extend(y[te])
    return np.mean(accs), accs, np.array(all_preds), np.array(all_trues), le


def run_baselines(hidden_states, labels, layer, n_splits=5, random_state=42):
    le = LabelEncoder()
    y = le.fit_transform(labels)
    X = hidden_states[:, layer, :].copy()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    y_rand = sk_shuffle(y, random_state=random_state)
    rand_accs = []
    for tr, te in skf.split(X, y):
        clf = fit_logreg(X[tr], y_rand[tr])
        rand_accs.append(accuracy_score(y_rand[te], clf.predict(X[te])))

    rng = np.random.default_rng(random_state)
    X_shuf = X.copy()
    for j in range(X_shuf.shape[1]):
        rng.shuffle(X_shuf[:, j])
    shuf_accs = []
    for tr, te in skf.split(X_shuf, y):
        clf = fit_logreg(X_shuf[tr], y[tr])
        shuf_accs.append(accuracy_score(y[te], clf.predict(X_shuf[te])))

    return {
        "random_label_mean": float(np.mean(rand_accs)),
        "random_label_std": float(np.std(rand_accs)),
        "shuffled_hidden_mean": float(np.mean(shuf_accs)),
        "shuffled_hidden_std": float(np.std(shuf_accs)),
    }


def run_topic_transfer(hidden_states, labels, topics, layer,
                       train_topic="PTJ", test_topic="SMK"):
    labels = np.array(labels)
    topics = np.array(topics)
    train_idx = np.where(topics == train_topic)[0]
    test_idx = np.where(topics == test_topic)[0]

    le = LabelEncoder()
    y_all = le.fit_transform(labels)
    clf = fit_logreg(hidden_states[train_idx, layer, :], y_all[train_idx])
    pred = clf.predict(hidden_states[test_idx, layer, :])
    y_test = y_all[test_idx]

    return {
        "train_topic": train_topic,
        "test_topic": test_topic,
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro")),
        "cm_norm": confusion_matrix(y_test, pred, normalize="true"),
        "label_encoder": le,
    }


def plot_layerwise(all_results, out_path):
    fig, axes = plt.subplots(1, len(all_results), figsize=(6 * len(all_results), 5))
    if len(all_results) == 1:
        axes = [axes]
    chance = 1 / len(PRIMARY_L1)

    for ax, (name, res) in zip(axes, all_results.items()):
        pk = res["accuracy"].idxmax()
        ax.plot(res["layer"], res["accuracy"], "o-", color="steelblue")
        ax.fill_between(
            res["layer"],
            res["accuracy"] - res["accuracy_std"],
            res["accuracy"] + res["accuracy_std"],
            alpha=0.2, color="steelblue",
        )
        ax.axhline(chance, color="gray", linestyle="--",
                   label=f"Chance ({chance:.2f})")
        ax.axvline(pk, color="red", linestyle=":",
                   label=f"Peak L{pk} ({res.loc[pk, 'accuracy']:.3f})")
        ax.set(xlabel="Layer", ylabel="Accuracy", title=name,
               ylim=(0, 1), xticks=res["layer"])
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


def main():
    os.makedirs("data", exist_ok=True)

    labels_all = np.load("data/labels_v2.npy", allow_pickle=True).tolist()
    df_primary = pd.read_csv("data/df_primary_v2.csv")

    mask = np.array([l in PRIMARY_L1 for l in labels_all])
    labels_learner = [l for l in labels_all if l in PRIMARY_L1]
    topics_learner = df_primary.loc[mask, "topic"].tolist()

    model_configs = [
        ("mBERT",       np.load("data/mbert_hidden_states_v2.npy")[mask]),
        ("XLM-R",       np.load("data/xlmr_hidden_states_v2.npy")[mask]),
        ("mDeBERTa-v3", np.load("data/mdeberta_hidden_states_v2.npy")[mask]),
    ]

    all_results = {}
    for name, hs in model_configs:
        print(f"\n=== {name} ===")
        res, _ = run_probe(hs, labels_learner)
        res.to_csv(f"data/{name.lower().replace('-','_')}_probe_results.csv", index=False)
        all_results[name] = res

    print("\n=== Peak Layer Summary ===")
    peak_layers = {}
    for name, res in all_results.items():
        pk = int(res["accuracy"].idxmax())
        peak_layers[name] = pk
        print(f"{name:15s}: Layer {pk:2d}  acc={res.loc[pk,'accuracy']:.4f}")

    print("\n=== Baselines (mBERT) ===")
    mbert_hs = next(hs for n, hs in model_configs if n == "mBERT")
    baselines = run_baselines(mbert_hs, labels_learner, peak_layers["mBERT"])
    print(baselines)
    pd.DataFrame([{"model": "mBERT", **baselines}]).to_csv(
        "data/baselines.csv", index=False)

    print("\n=== Cross-topic Validation ===")
    topic_rows = []
    for name, hs in model_configs:
        peak = peak_layers[name]
        for tr, te in [("PTJ", "SMK"), ("SMK", "PTJ")]:
            out = run_topic_transfer(hs, labels_learner, topics_learner, peak, tr, te)
            topic_rows.append({
                "model": name, "layer": peak,
                "train_topic": tr, "test_topic": te,
                "accuracy": out["accuracy"], "macro_f1": out["macro_f1"],
            })
            pd.DataFrame(
                out["cm_norm"],
                index=out["label_encoder"].classes_,
                columns=out["label_encoder"].classes_,
            ).to_csv(f"data/{name.lower().replace('-','_')}_{tr}_to_{te}_cm.csv")

    pd.DataFrame(topic_rows).to_csv("data/topic_transfer_results.csv", index=False)
    print(pd.DataFrame(topic_rows).to_string(index=False))

    plot_layerwise(all_results, "data/figure_layerwise_probe.png")


if __name__ == "__main__":
    main()
