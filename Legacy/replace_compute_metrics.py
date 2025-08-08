# 🔧 FIXED: Replace the problematic compute_metrics function in your notebook
# 
# INSTRUCTIONS:
# 1. Open your notebook in Colab
# 2. Find the cell that contains the problematic compute_metrics function
# 3. Replace the entire function with the fixed version below
# 4. Run the cell to update the function
# 5. Continue with your training

# 🔧 FIXED VERSION - Copy and paste this into your notebook:
"""
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.sigmoid(torch.tensor(logits))
    preds = (probs > 0.5).int().numpy()
    
    # 🔧 FIX: Handle labels properly - check if it's already numpy array
    if hasattr(labels, 'numpy'):
        # If labels is a torch tensor, convert to numpy
        labels = labels.numpy()
    # If labels is already a numpy array, no conversion needed
    
    from sklearn.metrics import f1_score, accuracy_score
    macro = f1_score(labels, preds, average="macro", zero_division=0)
    micro = f1_score(labels, preds, average="micro", zero_division=0)
    exact = (preds == labels).all(axis=1).mean()
    return {"macro_f1": macro, "micro_f1": micro, "exact_match": exact}
"""

# 🔧 ALTERNATIVE: If you want to test the fix first, run this code:
import torch
import numpy as np
from sklearn.metrics import f1_score

def compute_metrics_fixed(eval_pred):
    """
    Fixed version of compute_metrics that handles both torch tensors and numpy arrays
    """
    logits, labels = eval_pred
    probs = torch.sigmoid(torch.tensor(logits))
    preds = (probs > 0.5).int().numpy()
    
    # 🔧 FIX: Handle labels properly - check if it's already numpy array
    if hasattr(labels, 'numpy'):
        # If labels is a torch tensor, convert to numpy
        labels = labels.numpy()
    # If labels is already a numpy array, no conversion needed
    
    from sklearn.metrics import f1_score, accuracy_score
    macro = f1_score(labels, preds, average="macro", zero_division=0)
    micro = f1_score(labels, preds, average="micro", zero_division=0)
    exact = (preds == labels).all(axis=1).mean()
    return {"macro_f1": macro, "micro_f1": micro, "exact_match": exact}

# Test the fixed function
if __name__ == "__main__":
    print("✅ Fixed compute_metrics function ready!")
    print("\n📝 STEPS TO FIX YOUR NOTEBOOK:")
    print("1. Open your notebook in Colab")
    print("2. Find the cell with the problematic compute_metrics function")
    print("3. Replace it with the fixed version above")
    print("4. Run the cell to update the function")
    print("5. Continue with your training")
    
    # Test with dummy data
    print("\n🧪 Testing the fixed function...")
    dummy_logits = np.random.randn(10, 5)  # 10 samples, 5 classes
    dummy_labels = np.random.randint(0, 2, (10, 5))  # Binary labels
    
    try:
        result = compute_metrics_fixed((dummy_logits, dummy_labels))
        print(f"✅ Test successful! Result: {result}")
    except Exception as e:
        print(f"❌ Test failed: {e}") 