# 🔧 DIRECT FIX FOR YOUR NOTEBOOK
# 
# INSTRUCTIONS:
# 1. Copy the code below
# 2. Paste it into a NEW cell in your notebook
# 3. Run the cell to redefine the compute_metrics function
# 4. Continue with your training

# 🔧 COPY AND PASTE THIS INTO A NEW CELL IN YOUR NOTEBOOK:

"""
# 🔧 FIXED: Replace the problematic compute_metrics function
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

print("✅ Fixed compute_metrics function loaded!")
print("🔧 The AttributeError should now be resolved.")
print("🚀 You can continue with your training now.")
"""

# 🔧 ALTERNATIVE: If you want to test it first, run this code:
import torch
import numpy as np
from sklearn.metrics import f1_score

def test_fixed_compute_metrics():
    """Test the fixed function with dummy data"""
    def compute_metrics_fixed(eval_pred):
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
    
    # Test with numpy arrays (the problematic case)
    dummy_logits = np.random.randn(10, 5)  # 10 samples, 5 classes
    dummy_labels = np.random.randint(0, 2, (10, 5))  # Binary labels as numpy array
    
    try:
        result = compute_metrics_fixed((dummy_logits, dummy_labels))
        print(f"✅ Test successful! Result: {result}")
        return True
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

if __name__ == "__main__":
    print("🔧 FIX FOR YOUR NOTEBOOK")
    print("=" * 50)
    print("📝 STEPS:")
    print("1. Copy the code block above (between the triple quotes)")
    print("2. Paste it into a NEW cell in your notebook")
    print("3. Run the cell to redefine the compute_metrics function")
    print("4. Continue with your training")
    print("=" * 50)
    
    # Test the fix
    print("\n🧪 Testing the fix...")
    if test_fixed_compute_metrics():
        print("✅ Fix is working correctly!")
    else:
        print("❌ Fix needs adjustment") 