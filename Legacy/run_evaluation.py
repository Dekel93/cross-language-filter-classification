# 🎯 Run Model Evaluation Script
# Copy and paste this entire cell into Colab

import torch
import json
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline
from sklearn.metrics import f1_score, accuracy_score
import numpy as np

print("🚀 Starting Model Evaluation...")

# 1. Load model and tokenizer
MODEL_PATH = "/content/drive/MyDrive/NLP project/model"
print(f"📁 Loading model from: {MODEL_PATH}")

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    
    # Load label list
    with open(f"{MODEL_PATH}/label_list.json", "r") as f:
        label_list = json.load(f)
    
    print(f"✅ Model loaded with {len(label_list)} labels")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    raise

# 2. Load test dataset
test_df = pd.read_csv("/content/drive/MyDrive/NLP project/raw_data_real_queries.csv")
print(f"📊 Test dataset: {len(test_df)} samples")

# 3. Evaluate on test dataset
def evaluate_test_set():
    model.eval()
    all_preds = []
    all_labels = []
    
    print("🔍 Evaluating on test dataset...")
    for idx, row in test_df.iterrows():
        if idx % 100 == 0:
            print(f"   Processing sample {idx}/{len(test_df)}")
            
        # Tokenize input
        inputs = tokenizer(row['text'], return_tensors="pt", truncation=True, padding=True, max_length=96)
        
        # Get predictions
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.sigmoid(outputs.logits).squeeze()
            preds = (probs > 0.5).int().numpy()
        
        # Convert labels to binary vector
        labels_vec = [0] * len(label_list)
        for label in eval(row['labels']):
            if label in label_list:
                labels_vec[label_list.index(label)] = 1
        
        all_preds.append(preds)
        all_labels.append(labels_vec)
    
    # Calculate metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    micro_f1 = f1_score(all_labels, all_preds, average="micro")
    exact_match = (all_preds == all_labels).all(axis=1).mean()
    
    print(f"\n📊 Test Set Evaluation Results:")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Micro F1: {micro_f1:.4f}")
    print(f"Exact Match: {exact_match:.4f}")

# 4. Demo on new examples
def demo_new_examples():
    examples = [
        "luxury hotel in paris with spa and swimming pool",
        "cheap flights to bangkok for family vacation",
        "all inclusive resort in mexico with kids club",
        "business hotel in london near airport",
        "romantic getaway in santorini with private pool",
        "budget hostel in berlin for backpackers",
        "5 star resort in maldives with overwater bungalows",
        "ski resort in switzerland with equipment rental"
    ]
    
    print(f"\n🎯 Demo on New Examples:")
    pipeline = TextClassificationPipeline(
        model=model, 
        tokenizer=tokenizer,
        function_to_apply="sigmoid",
        top_k=5,
        device=0 if torch.cuda.is_available() else -1
    )
    
    for example in examples:
        results = pipeline(example)
        predicted_labels = [item['label'] for item in results if item['score'] > 0.5]
        print(f"\nQuery: {example}")
        print(f"Predicted filters: {predicted_labels}")

# Run evaluation
if __name__ == "__main__":
    evaluate_test_set()
    demo_new_examples()
    print("\n✅ Evaluation complete!") 