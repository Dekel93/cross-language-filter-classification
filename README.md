## Cross‑Language Fine‑Tuning for Filter Classification in Travel Search

Multilingual, multi‑label classification to map free‑text travel queries (e.g., “5 star hotel in Athens with breakfast”) to a fixed catalog of filters (destinations, hotel stars, meal plans, add‑ons). We fine‑tune a multilingual encoder on English only and evaluate zero‑shot transfer to German and Hebrew.

- **Model**: `xlm-roberta-base` with a sigmoid head (multi‑label)
- **Training data**: ~11k synthetic English queries covering the catalog
- **Evaluation**: zero‑shot on DE/HE curated real queries; in‑language on EN
- **Key finding**: strong precision off‑English, recall drops in DE and especially HE; main failure mode is under‑prediction


## Quickstart (Google Colab + Google Drive)

This project is designed to run end‑to‑end in Google Colab Pro, with datasets and model artifacts stored in Google Drive.

1) Open Colab and enable GPU
- Runtime → Change runtime type → Hardware accelerator: GPU (T4/A100 preferred)

2) Install dependencies

```bash
pip install -q transformers datasets peft accelerate scikit-learn pandas torch
```

3) Mount Google Drive in your Colab

```python
from google.colab import drive
drive.mount('/content/drive')
```

4) Recommended Drive structure

```
/content/drive/MyDrive/NLP project/
  ├── data/
  │   ├── synthetic_queries.json
  │   ├── eval_en.json
  │   ├── eval_de.json
  │   ├── eval_he.json
  │   └── filter_inventory.csv
  ├── models/
  │   └── fine_tuned_xlmr_filters_YYYYMMDD_HHMMSS/
  │       ├── config.json, pytorch_model.bin, tokenizer files
  │       └── label_list.json
  └── notebooks/ (optional)
```

5) Train or evaluate
- For training/fine‑tuning: open `fine_tune_filters_xlmr.ipynb`
- For zero‑shot evaluation: open `zero_shot_multilingual_eval_xlmr.ipynb`
- For a quick demo script: copy `evaluate_model.py` into a Colab cell, set `MODEL_PATH` to your Drive model folder, and run


## Repository contents

- `fine_tune_filters_xlmr.ipynb`: end‑to‑end notebook to fine‑tune XLM‑R on synthetic EN data and save the model to Drive
- `zero_shot_multilingual_eval_xlmr.ipynb`: evaluate the fine‑tuned model zero‑shot on DE/HE and in‑language on EN; includes threshold sweep utilities
- `evaluate_model.py`: small Colab‑friendly script to load a saved model from Drive and run demo predictions on a CSV or example queries
- `filter_inventory.csv`: canonical catalog of filters (IDs, categories, canonical English values)
- `synthetic_queries.json`: ~11k synthetic EN training samples that cover the catalog (query + multi‑label targets)
- `eval_en.json`, `eval_de.json`, `eval_he.json`: curated real‑query evaluation sets (personal identifiers removed)
- `raw_queries_he.csv`: raw Hebrew queries snapshot used during exploration
- `Legacy/`: prior/alternative scripts and experiments that were ultimately not used in the final pipeline (see Legacy note below)


## How to train (Colab)

1) Prepare data in Drive
- Place `synthetic_queries.json` and `filter_inventory.csv` under `.../NLP project/data/`

2) Open `fine_tune_filters_xlmr.ipynb`
- Select GPU runtime
- Update any Drive paths at the top of the notebook to match your folder structure

3) Configure training
- Backbone: `xlm-roberta-base`
- Optimizer: AdamW (lr 2e-5, weight decay 0.01)
- Batch size: 16 (use gradient accumulation if needed)
- Optional: LoRA adapter (rank 16, α=32, dropout 0.05) for efficient finetuning

4) Run training cells
- The notebook saves a model directory to Drive, e.g. `.../models/fine_tuned_xlmr_filters_YYYYMMDD_HHMMSS/`, including `label_list.json`

5) Choose a decision threshold
- Sweep on an EN dev split and select `t` (we used `t = 0.30`)


## How to evaluate / demo

Option A: Notebook
- Open `zero_shot_multilingual_eval_xlmr.ipynb`
- Point to the saved model directory and the `eval_*.json` files
- Run cells to compute micro/macro P/R/F1, subset accuracy, Hamming loss, and plots

Option B: Minimal script demo
- Open a Colab, mount Drive, and paste `evaluate_model.py` into a cell
- Set `MODEL_PATH` to your saved model directory on Drive
- Optionally set `TEST_DATA_PATH` to a CSV with a `User Query` column to print top predictions


## Results (from the project report)

| Lang | micro‑P | micro‑R | micro‑F1 | macro‑P | macro‑R | macro‑F1 | Subset Acc. | Hamming Loss |
|------|---------|---------|----------|---------|---------|----------|-------------|--------------|
| EN   | 0.7197  | 0.5413  | 0.6179   | 0.1221  | 0.1210  | 0.1152   | 0.5413      | 0.00362      |
| DE (ZS) | 0.6429 | 0.3333 | 0.4390  | 0.0908  | 0.0754  | 0.0740   | 0.4400      | 0.00461      |
| HE (ZS) | 0.7191 | 0.1823 | 0.2909  | 0.0301  | 0.0196  | 0.0168   | 0.4320      | 0.00481      |

- **Pattern**: as linguistic/script distance increases (EN → DE → HE), recall drops more than precision, leading to under‑prediction off‑English.
- **Avg predicted labels/query**: EN 0.704, DE 0.485, HE 0.237 vs. gold 0.936.
- **Threshold**: single global `t=0.30` (chosen on EN) is conservative for DE/HE.


## Using this project for your needs

1) Bring your catalog
- Replace or extend `filter_inventory.csv` with your own destination names, star ratings, board types, and add‑ons

2) Generate/curate training data
- Follow the schema used by `synthetic_queries.json` (query + dict of labels as multi‑hot)
- Aim to cover the full catalog; even 10–15k well‑covered synthetic EN samples can work

3) Fine‑tune and export
- Use `fine_tune_filters_xlmr.ipynb` to train and save the model + `label_list.json` to Drive

4) Calibrate thresholds per language
- If you have small DE/HE dev subsets (50–100 queries), tune a per‑language `t` to trade some precision for recall

5) Improve recall where it hurts
- Add alias dictionaries to normalize variants (e.g., BB/B&B/Bed & Breakfast; local spellings/transliterations)
- Top up with a few dozen labeled DE/HE examples for the worst‑drop labels and continue fine‑tuning (full model or adapters only)
- Hide zero‑support labels until evidence accrues to avoid macro‑F1 drag from the long tail

6) Integrate
- For inference, load the Drive‑saved directory with `AutoTokenizer`/`AutoModelForSequenceClassification` and apply sigmoid + threshold per label
- Keep `label_list.json` alongside the model to map indices → label names


## Reproducibility notes

- Code: Python + HuggingFace `transformers`/`datasets`; optional LoRA (via `peft`); training/eval designed for Google Colab
- Runtime: Colab GPU (T4/A100 when available) is sufficient for ~11k EN samples
- Thresholding: scripted sweep on EN dev; we used `t=0.30`
- Data privacy: provided `eval_*.json` are curated and de‑identified; raw user data is not included


## Legacy note

The `Legacy/` folder contains earlier experiments and alternative pipelines (e.g., separate training scripts, evaluation utilities, translation helpers). These helped shape the final approach but were not adopted in the final workflow due to complexity, brittleness, or weaker results. They can be useful for reference or further experimentation but are not required for reproducing the main results.


## Citation / References

- Conneau et al., “Unsupervised Cross‑lingual Representation Learning at Scale” (ACL 2020)
- Yu et al., “An Empirical Study on Co‑Training and Contrastive Learning for Cross‑Lingual Transfer” (EMNLP 2021)
- Lin et al., “mPLMSim: Better Cross‑Lingual Similarity from Multilingual PLMs” (EACL Findings 2024)
- Shi & Mihalcea, “Cross‑Language Text Classification via Model Translation with Semi‑Supervised Learning” (EMNLP 2010)
- Cowan et al., “Travel Query Named‑Entity Recognition” (AAAI 2015)


