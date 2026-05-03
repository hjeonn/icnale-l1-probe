import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


CEFR_MAP = {
    "A2_0": "A2",
    "B1_1": "B1L",
    "B1_2": "B1H",
    "B2_0": "B2",
    "XX_1": "NS",
    "XX_2": "NS",
    "XX_3": "NS",
}

PRIMARY_L1 = ["KOR", "JPN", "CHN", "THA"]
TARGET_CEFR = ["A2", "B1L", "B1H"]
N_PER_CELL = 40


def parse_filename(filename):
    stem = Path(filename).stem
    parts = stem.split("_")
    l1 = parts[1]
    topic = parts[2][:3]
    cefr_raw = f"{parts[4]}_{parts[5]}"
    cefr = CEFR_MAP.get(cefr_raw, cefr_raw)
    return {"l1": l1, "topic": topic, "cefr": cefr}


def load_icnale(base_dir, target_l1s=None):
    records = []
    for folder in sorted(Path(base_dir).iterdir()):
        if not folder.is_dir():
            continue
        for txt_file in sorted(folder.glob("*.txt")):
            try:
                meta = parse_filename(txt_file.name)
            except (IndexError, KeyError):
                continue
            if target_l1s and meta["l1"] not in target_l1s:
                continue
            text = txt_file.read_text(encoding="utf-8", errors="replace").strip()
            records.append({
                "filename": txt_file.name,
                "l1": meta["l1"],
                "topic": meta["topic"],
                "cefr": meta["cefr"],
                "text": text,
            })
    return pd.DataFrame(records)


def sample_primary(df, primary_l1, target_cefr, n_per_cell, random_state=42):
    sampled = []
    df_learner = df[df["l1"].isin(primary_l1)]
    for l1 in primary_l1:
        for cefr in target_cefr:
            for topic in ["PTJ", "SMK"]:
                cell = df_learner[
                    (df_learner["l1"] == l1) &
                    (df_learner["cefr"] == cefr) &
                    (df_learner["topic"] == topic)
                ]
                n = min(n_per_cell, len(cell))
                if n == 0:
                    print(f"[WARN] empty cell: {l1}/{cefr}/{topic}")
                    continue
                sampled.append(cell.sample(n=n, random_state=random_state))
    return pd.concat(sampled).reset_index(drop=True)


def main(args):
    os.makedirs("data", exist_ok=True)

    all_l1s = PRIMARY_L1 + ["ENS"]
    df = load_icnale(args.base_dir, target_l1s=all_l1s)
    print(f"Loaded {len(df)} essays")

    df_primary = sample_primary(df, PRIMARY_L1, TARGET_CEFR, N_PER_CELL, args.random_state)
    df_primary["word_count"] = df_primary["text"].apply(lambda x: len(str(x).split()))
    df_primary["is_learner"] = True

    print(f"\nSampled dataset: {len(df_primary)} essays")
    print(df_primary.groupby(["l1", "cefr"]).size().unstack(fill_value=0))
    print("\nMean word count by L1:")
    print(df_primary.groupby("l1")["word_count"].mean().round(1))

    df_primary.to_csv("data/df_primary_v2.csv", index=False, encoding="utf-8-sig")
    print("\nSaved: data/df_primary_v2.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", type=str, required=True,
                        help="Path to WE_1_Classified_Unmerged directory")
    parser.add_argument("--random_state", type=int, default=42)
    main(parser.parse_args())
