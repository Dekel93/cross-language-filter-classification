import os
import json
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from datasets import Dataset, Features, Value, Array2D
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)

from utils import (
    ensure_dir,
    load_label_list,
    load_synthetic_json,
    train_val_test_split,
    compute_pos_weight,
    compute_metrics_from_logits,
)


def tokenize_function(examples, tokenizer, max_length: int):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding=False,
        max_length=max_length,
    )


@dataclass
class BCEWithLogitsLossWrapper:
    pos_weight: torch.Tensor
    label_smoothing: float = 0.0

    def __call__(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self.label_smoothing > 0:
            smooth_pos = 1.0 - self.label_smoothing
            smooth_neg = 0.0 + self.label_smoothing
            labels = labels * smooth_pos + (1.0 - labels) * smooth_neg
        loss_fct = torch.nn.BCEWithLogitsLoss(pos_weight=self.pos_weight.to(logits.device))
        return loss_fct(logits, labels)


def main():
    # Colab paths (adjust as needed)
    drive_root = os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/NLP project")
    data_dir = os.path.join(drive_root)
    output_root = os.path.join(drive_root)

    filter_csv = os.path.join(data_dir, "filter_inventory.csv")
    train_json = os.path.join(data_dir, "synthetic_queries.json")

    label_list = load_label_list(filter_csv)
    num_labels = len(label_list)

    # Save label_list alongside model later
    print(f"Loaded {num_labels} labels")

    # Load data
    df = load_synthetic_json(train_json, label_list)
    train_df, val_df, test_df = train_val_test_split(df, train_frac=0.84, val_frac=0.08, seed=42)

    # Build datasets
    features = Features({
        "text": Value("string"),
        "labels": Array2D(shape=(1, num_labels), dtype="int64"),
    })

    # Hugging Face Datasets expects arrays; store labels in list form per row
    train_ds = Dataset.from_dict({
        "text": train_df["text"].tolist(),
        "labels": [x.reshape(1, -1) for x in train_df["labels_vec"].to_list()],
    })
    val_ds = Dataset.from_dict({
        "text": val_df["text"].tolist(),
        "labels": [x.reshape(1, -1) for x in val_df["labels_vec"].to_list()],
    })
    test_ds = Dataset.from_dict({
        "text": test_df["text"].tolist(),
        "labels": [x.reshape(1, -1) for x in test_df["labels_vec"].to_list()],
    })

    model_name = os.environ.get("MODEL_NAME", "xlm-roberta-base")
    max_length = int(os.environ.get("MAX_LENGTH", 128))

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def _tok(batch):
        return tokenize_function(batch, tokenizer, max_length)

    train_ds = train_ds.map(_tok, batched=True, remove_columns=["text"])
    val_ds = val_ds.map(_tok, batched=True, remove_columns=["text"])
    test_ds = test_ds.map(_tok, batched=True, remove_columns=["text"])

    # Convert labels to float tensors in Trainer
    def _format_labels(examples):
        # from (1, L) to (L,)
        labels = np.array(examples["labels"])  # shape [B, 1, L]
        labels = labels.squeeze(1)
        examples["labels"] = labels
        return examples

    train_ds = train_ds.map(_format_labels, batched=True)
    val_ds = val_ds.map(_format_labels, batched=True)
    test_ds = test_ds.map(_format_labels, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        problem_type="multi_label_classification",
        torch_dtype=torch.float32,
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

    # Compute class weights
    y_all = np.vstack(train_df["labels_vec"].to_list())
    pos_weight = compute_pos_weight(y_all)
    loss_wrapper = BCEWithLogitsLossWrapper(pos_weight=pos_weight, label_smoothing=0.0)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        return compute_metrics_from_logits(np.array(logits), np.array(labels), threshold=0.5)

    def custom_loss_func(model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss = loss_wrapper(logits, labels.float())
        return (loss, outputs) if return_outputs else loss

    # Training args optimized for Colab T4/A100
    output_dir = os.path.join(output_root, "fine_tuned_xlmr_filters")
    ensure_dir(output_dir)

    training_args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=3,
        weight_decay=0.01,
        evaluation_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=2,
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        dataloader_num_workers=2,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # Override loss for multi-label BCE
    trainer.compute_loss = custom_loss_func  # type: ignore

    trainer.train()

    # Evaluate on held-out test
    test_metrics = trainer.evaluate(eval_dataset=test_ds)
    print("Test metrics:", test_metrics)

    # Save artifacts
    final_dir = os.path.join(output_root, f"fine_tuned_xlmr_filters_{trainer.state.global_step}")
    ensure_dir(final_dir)
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)

    with open(os.path.join(final_dir, "label_list.json"), "w", encoding="utf-8") as f:
        json.dump(label_list, f, ensure_ascii=False, indent=2)

    with open(os.path.join(final_dir, "training_metadata.json"), "w", encoding="utf-8") as f:
        json.dump({
            "model_name": model_name,
            "num_labels": num_labels,
            "max_length": max_length,
            "train_size": len(train_df),
            "val_size": len(val_df),
            "test_size": len(test_df),
            "best_step": trainer.state.global_step,
            "test_metrics": test_metrics,
        }, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()


