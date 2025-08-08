# 🎯 Run Model Evaluation Script
# Copy-paste this entire script into your Colab notebook cell and run it!

import torch
import json
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline
from sklearn.metrics import f1_score, accuracy_score
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

print("🚀 Starting Model Evaluation...")

# 1. Load model and tokenizer
# Update this path to match your saved model directory!
MODEL_PATH = "/content/drive/MyDrive/NLP project/fine_tuned_xlmr_filters_20250804_234954"  # Updated to Google Drive path
print(f"📁 Loading model from: {MODEL_PATH}")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ MODEL_PATH does not exist: {MODEL_PATH}")

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    
    # Load label list
    label_list_path = os.path.join(MODEL_PATH, "label_list.json")
    with open(label_list_path, "r") as f:
        label_list = json.load(f)
    
    print(f"✅ Model loaded with {len(label_list)} labels")
except Exception as e:
    print(f"❌ Error loading model or label list: {e}")
    raise

# 2. Load test dataset
TEST_DATA_PATH = "/content/drive/MyDrive/NLP project/raw_data_real_queries.csv"  # Updated to Google Drive path
if not os.path.exists(TEST_DATA_PATH):
    raise FileNotFoundError(f"❌ Test data not found: {TEST_DATA_PATH}")
test_df = pd.read_csv(TEST_DATA_PATH)
print(f"📊 Test dataset: {len(test_df)} samples")

# Check column names
print(f"📋 Available columns: {list(test_df.columns)}")

# 3. Demo on test dataset (since we don't have labels for evaluation)
def demo_test_set():
    model.eval()
    
    print("🔍 Running demo on test dataset...")
    
    # Process first 10 examples for demo
    demo_samples = test_df.head(10)
    
    for idx, row in demo_samples.iterrows():
        # Use the correct column name
        query_text = row['User Query']
        print(f"\n--- Sample {idx + 1} ---")
        print(f"Query: {query_text}")
        
        try:
            # Tokenize input
            inputs = tokenizer(query_text, return_tensors="pt", truncation=True, padding=True, max_length=96)
            
            # Get predictions
            with torch.no_grad():
                outputs = model(**inputs)
                probs = torch.sigmoid(outputs.logits).squeeze()
                
                # Get top 5 predictions
                top_indices = torch.topk(probs, min(5, len(label_list))).indices
                top_scores = torch.topk(probs, min(5, len(label_list))).values
                
                predicted_labels = []
                print("Top predictions:")
                for i, (idx_pred, score) in enumerate(zip(top_indices, top_scores)):
                    label = label_list[idx_pred.item()]
                    score_val = score.item()
                    print(f"  {i+1}. {label}: {score_val:.3f}")
                    if score_val > 0.5:
                        predicted_labels.append(label)
                
                print(f"Predicted filters (score > 0.5): {predicted_labels}")
                
        except Exception as e:
            print(f"❌ Error processing query: {e}")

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
    
    for example in examples:
        print(f"\nQuery: {example}")
        
        try:
            # Tokenize input
            inputs = tokenizer(example, return_tensors="pt", truncation=True, padding=True, max_length=96)
            
            # Get predictions
            with torch.no_grad():
                outputs = model(**inputs)
                probs = torch.sigmoid(outputs.logits).squeeze()
                
                # Get top 5 predictions
                top_indices = torch.topk(probs, min(5, len(label_list))).indices
                top_scores = torch.topk(probs, min(5, len(label_list))).values
                
                predicted_labels = []
                print("Top predictions:")
                for i, (idx_pred, score) in enumerate(zip(top_indices, top_scores)):
                    label = label_list[idx_pred.item()]
                    score_val = score.item()
                    print(f"  {i+1}. {label}: {score_val:.3f}")
                    if score_val > 0.5:
                        predicted_labels.append(label)
                
                print(f"Predicted filters (score > 0.5): {predicted_labels}")
                
        except Exception as e:
            print(f"❌ Error processing query: {e}")

# Run evaluation
if __name__ == "__main__":
    demo_test_set()
    demo_new_examples()
    print("\n✅ Evaluation complete!") 