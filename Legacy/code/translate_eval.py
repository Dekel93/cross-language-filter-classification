import json
import os
from typing import List, Dict

import os
import time
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from deep_translator import GoogleTranslator


def batched(items: List[str], batch_size: int) -> List[List[str]]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def build_m2m_model(device: int = -1):
    model_name = "facebook/m2m100_418M"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, use_safetensors=True)
    if device >= 0 and torch.cuda.is_available():
        model = model.to(f"cuda:{device}")
    return tokenizer, model


def translate_with_model(
    tokenizer: AutoTokenizer,
    model: AutoModelForSeq2SeqLM,
    texts: List[str],
    src_lang: str,
    tgt_langs: List[str],
    batch_size: int = 8,
) -> List[List[str]]:
    all_outputs: List[List[str]] = [[] for _ in tgt_langs]
    tokenizer.src_lang = src_lang
    with torch.inference_mode():
        for chunk in batched(texts, batch_size):
            enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=512)
            if next(model.parameters()).is_cuda:
                enc = {k: v.to(model.device) for k, v in enc.items()}
            for idx, tgt in enumerate(tgt_langs):
                generated = model.generate(
                    **enc,
                    forced_bos_token_id=tokenizer.get_lang_id(tgt),
                    max_length=256,
                )
                decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
                all_outputs[idx].extend(decoded)
    return all_outputs


def main():
    base_dir = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
    input_path = os.path.join(base_dir, "eval_he.json")
    output_en_path = os.path.join(base_dir, "eval_en.json")
    output_de_path = os.path.join(base_dir, "eval_de.json")

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    with open(input_path, "r", encoding="utf-8") as f:
        data: List[Dict] = json.load(f)

    heb_texts: List[str] = [str(item.get("query", "")) for item in data]

    # Prefer GPU if available via environment variable (CUDA visible), else CPU
    device = 0 if os.environ.get("CUDA_VISIBLE_DEVICES") else -1

    backend = os.environ.get("TRANSLATION_BACKEND", "google").lower()
    if backend == "hf":
        tokenizer, model = build_m2m_model(device=device)
        en_texts, de_texts = translate_with_model(
            tokenizer, model, heb_texts, src_lang="he", tgt_langs=["en", "de"], batch_size=8
        )
    else:
        # Google Translate via deep-translator with batching and dedupe
        unique_texts = list(dict.fromkeys(heb_texts))
        text_to_en: Dict[str, str] = {}
        text_to_de: Dict[str, str] = {}
        batch_size = 50
        # Use 'iw' code for Hebrew per Google mapping in deep-translator
        en_translator = GoogleTranslator(source="iw", target="en")
        de_translator = GoogleTranslator(source="iw", target="de")
        for i in range(0, len(unique_texts), batch_size):
            chunk = unique_texts[i : i + batch_size]
            try:
                en_chunk = [en_translator.translate(t) for t in chunk]
                de_chunk = [de_translator.translate(t) for t in chunk]
            except Exception:
                # retry once after short backoff; also try auto-detect source
                time.sleep(2)
                en_translator = GoogleTranslator(source="auto", target="en")
                de_translator = GoogleTranslator(source="auto", target="de")
                en_chunk = [en_translator.translate(t) for t in chunk]
                de_chunk = [de_translator.translate(t) for t in chunk]
            for t, en_t, de_t in zip(chunk, en_chunk, de_chunk):
                text_to_en[t] = en_t
                text_to_de[t] = de_t
            time.sleep(0.5)
        en_texts = [text_to_en[t] for t in heb_texts]
        de_texts = [text_to_de[t] for t in heb_texts]

    # Build outputs while preserving labels as-is
    en_items: List[Dict] = []
    de_items: List[Dict] = []
    for item, en_q, de_q in zip(data, en_texts, de_texts):
        labels = item.get("labels", {})
        en_items.append({"query": en_q, "labels": labels})
        de_items.append({"query": de_q, "labels": labels})

    with open(output_en_path, "w", encoding="utf-8") as f:
        json.dump(en_items, f, ensure_ascii=False, indent=2)

    with open(output_de_path, "w", encoding="utf-8") as f:
        json.dump(de_items, f, ensure_ascii=False, indent=2)

    print(f"Wrote EN to {output_en_path} ({len(en_items)} items)")
    print(f"Wrote DE to {output_de_path} ({len(de_items)} items)")


if __name__ == "__main__":
    main()


