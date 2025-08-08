# 🔧 FIXED: Corrected compute_metrics function to handle numpy arrays properly
import torch
import numpy as np
from sklearn.metrics import f1_score, accuracy_score

def compute_metrics(eval_pred):
    """
    Fixed compute_metrics function that properly handles both torch tensors and numpy arrays.
    
    Args:
        eval_pred: Tuple of (logits, labels) where logits are predictions and labels are ground truth
        
    Returns:
        dict: Dictionary containing macro_f1, micro_f1, and exact_match metrics
    """
    logits, labels = eval_pred
    
    # Convert logits to probabilities
    probs = torch.sigmoid(torch.tensor(logits))
    preds = (probs > 0.5).int().numpy()
    
    # 🔧 FIX: Handle labels properly - check if it's already numpy array
    if hasattr(labels, 'numpy'):
        # If labels is a torch tensor, convert to numpy
        labels = labels.numpy()
    # If labels is already a numpy array, no conversion needed
    
    # Calculate metrics
    macro = f1_score(labels, preds, average="macro", zero_division=0)
    micro = f1_score(labels, preds, average="micro", zero_division=0)
    exact = (preds == labels).all(axis=1).mean()
    
    return {
        "macro_f1": float(macro), 
        "micro_f1": float(micro), 
        "exact_match": float(exact)
    }

# Example usage:
if __name__ == "__main__":
    print("✅ Fixed compute_metrics function ready to use!")
    print("🔧 The fix handles both torch tensors and numpy arrays properly.")
    print("📝 Copy this function to replace the problematic one in your notebook.") 