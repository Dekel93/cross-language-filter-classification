import os
import json
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from utils import (
    ensure_dir,
    batched,
    threshold_sweep,
    flatten_label_values,
    encode_labels_multi_hot,
)


def load_artifacts(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    with open(os.path.join(model_path, "label_list.json"), "r", encoding="utf-8") as f:
        label_list = json.load(f)
    model.eval()
    return tokenizer, model, label_list


def predict_probabilities(texts, tokenizer, model, max_length: int = 128, batch_size: int = 64) -> np.ndarray:
    probs_list = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    for batch in batched(list(texts), batch_size):
        enc = tokenizer(batch, truncation=True, padding=True, max_length=max_length, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**enc).logits
            probs = torch.sigmoid(logits).cpu().numpy()
        probs_list.append(probs)
    return np.vstack(probs_list)


def _load_texts_and_labels_from_csv(csv_path: str, num_labels: int) -> Tuple[List[str], np.ndarray]:
    df = pd.read_csv(csv_path)
    if "labels_vec" not in df.columns:
        if "labels" in df.columns:
            raise ValueError("labels_vec column is missing. Please add a column with multi-hot vectors per sample.")
        else:
            raise ValueError("No labels found. Provide a labeled CSV with 'text' and 'labels_vec' columns.")
    texts = df["text"].astype(str).tolist()
    y_true = np.vstack(
        df["labels_vec"].apply(lambda x: np.array(eval(x) if isinstance(x, str) else x, dtype=np.int64)).to_numpy()
    )
    if y_true.shape[1] != num_labels:
        raise ValueError(f"labels_vec width {y_true.shape[1]} != expected {num_labels}")
    return texts, y_true


def _load_texts_and_labels_from_json(json_path: str, label_list: List[str]) -> Tuple[List[str], np.ndarray]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    texts: List[str] = []
    rows: List[np.ndarray] = []
    for item in data:
        text = str(item.get("query", ""))
        labels_dict = item.get("labels", {}) or {}
        flat_values = flatten_label_values(labels_dict)
        vec = encode_labels_multi_hot(flat_values, label_list)
        texts.append(text)
        rows.append(vec)
    if not rows:
        return texts, np.zeros((0, len(label_list)), dtype=np.int64)
    y_true = np.vstack(rows)
    return texts, y_true


def evaluate_labeled_csv(csv_path: str, tokenizer, model, num_labels: int, threshold: float = 0.5) -> Dict[str, float]:
    texts, y_true = _load_texts_and_labels_from_csv(csv_path, num_labels)
    y_prob = predict_probabilities(texts, tokenizer, model)
    y_pred = (y_prob >= threshold).astype(int)
    from sklearn.metrics import f1_score
    macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    micro = f1_score(y_true, y_pred, average="micro", zero_division=0)
    exact = (y_true == y_pred).all(axis=1).mean()
    return {"macro_f1": float(macro), "micro_f1": float(micro), "exact_match": float(exact)}


def evaluate_labeled_json(json_path: str, tokenizer, model, label_list: List[str], threshold: float = 0.5) -> Dict[str, float]:
    texts, y_true = _load_texts_and_labels_from_json(json_path, label_list)
    if y_true.size == 0:
        raise ValueError("JSON eval file appears empty or lacks label entries.")
    y_prob = predict_probabilities(texts, tokenizer, model)
    y_pred = (y_prob >= threshold).astype(int)
    from sklearn.metrics import f1_score
    macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    micro = f1_score(y_true, y_pred, average="micro", zero_division=0)
    exact = (y_true == y_pred).all(axis=1).mean()
    return {"macro_f1": float(macro), "micro_f1": float(micro), "exact_match": float(exact)}


def main():
    # Paths (override via env vars)
    drive_root = os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/NLP project")
    model_path = os.environ.get("MODEL_PATH", os.path.join(drive_root, "fine_tuned_xlmr_filters"))
    eval_en = os.environ.get("EVAL_EN", os.path.join(drive_root, "eval_en.csv"))
    eval_he = os.environ.get("EVAL_HE", os.path.join(drive_root, "eval_he.csv"))
    eval_de = os.environ.get("EVAL_DE", os.path.join(drive_root, "eval_de.csv"))

    tokenizer, model, label_list = load_artifacts(model_path)
    num_labels = len(label_list)

    results: Dict[str, Dict[str, float]] = {}

    # Optional: tune threshold on EN validation portion if provided as eval_en (CSV or JSON)
    tuned_threshold = float(os.environ.get("THRESHOLD", 0.5))
    if os.path.exists(eval_en):
        try:
            if eval_en.lower().endswith(".json"):
                texts, y_true = _load_texts_and_labels_from_json(eval_en, label_list)
            else:
                texts, y_true = _load_texts_and_labels_from_csv(eval_en, num_labels)
            if len(texts) >= 50:
                y_prob = predict_probabilities(texts, tokenizer, model)
                tuned_threshold, _ = threshold_sweep(y_true, y_prob)
                print(f"Chosen threshold on EN: {tuned_threshold:.2f}")
        except Exception as e:
            print(f"Skipping EN threshold tuning due to error: {e}")

    for lang, path in [("EN", eval_en), ("HE", eval_he), ("DE", eval_de)]:
        if os.path.exists(path):
            try:
                if path.lower().endswith(".json"):
                    metrics = evaluate_labeled_json(path, tokenizer, model, label_list, threshold=tuned_threshold)
                else:
                    metrics = evaluate_labeled_csv(path, tokenizer, model, num_labels, threshold=tuned_threshold)
                results[lang] = metrics
                print(f"{lang} metrics: {metrics}")
            except Exception as e:
                print(f"{lang} evaluation skipped: {e}")
        else:
            print(f"{lang} eval file not found: {path}")

    # Save results
    out_path = os.path.join(drive_root, "eval_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Saved metrics to {out_path}")


if __name__ == "__main__":
    main()


