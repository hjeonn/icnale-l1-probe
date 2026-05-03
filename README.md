# icnale-l1-probe

Code for the paper:

**L1-Aware Feedback for LLM-Based Language Tutoring: A Framework for Interpreting Learner Errors**  
Haein Jeon — HAIL Workshop @ AIED 2026 (Submitted)

Layer-wise probing experiments examining whether L1 identity is decodable from multilingual LLM representations when processing learner English (ICNALE corpus, 4 Asian L1 groups).

---

## Requirements

```
python >= 3.10
torch
transformers
scikit-learn
pandas
numpy
matplotlib
```

Install:

```bash
pip install torch transformers scikit-learn pandas numpy matplotlib
```

---

## Data

Download the ICNALE Written Essays corpus from https://language.sakura.ne.jp/icnale/  
Place the `WE_1_Classified_Unmerged` folder under `data/`.

---

## Usage

Run scripts in order:

```bash
python scripts/01_load_data.py
python scripts/02_extract_hidden_states.py
python scripts/03_probe_experiment.py
python scripts/04_error_analysis.py
```

Or use the notebooks in `notebooks/` for interactive exploration.

---

## Output

Results are saved under `data/`:

- `df_primary_v2.csv` — sampled dataset
- `*_hidden_states_v2.npy` — per-model hidden states
- `*_probe_results.csv` — layer-wise probe accuracy
- `baselines.csv` — control baseline results
- `topic_transfer_results.csv` — cross-topic validation
- `subgroup_results.csv` — verbal error subgroup analysis
