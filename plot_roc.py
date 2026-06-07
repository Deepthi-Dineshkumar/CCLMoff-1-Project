#!/usr/bin/env python3
"""
ROC Curve Plotter for Off-Target Predictions
Plots False Positive Rate vs True Positive Rate
"""
import plotext as plt
from sklearn.metrics import roc_curve, auc
import pandas as pd
import matplotlib.pyplot as mplplt

# Load your predictions
print("Loading predictions...")
data = pd.read_csv('outputs/predictions.tsv', sep='\t')

# Extract true labels and prediction scores
y_true = data['label']
y_scores = data['pred']

print(f"Total samples: {len(y_true)}")
print(f"Positive samples (off-targets): {sum(y_true)}")
print(f"Negative samples: {len(y_true) - sum(y_true)}")
print(f"Prediction score range: {y_scores.min():.3f} to {y_scores.max():.3f}")

# Calculate ROC curve
fpr, tpr, thresholds = roc_curve(y_true, y_scores)
roc_auc = auc(fpr, tpr)

# Plot ROC curve in terminal
plt.plot(fpr, tpr, label=f'CCLMoff (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], label='Random (AUC = 0.500)', marker='braille')

plt.title("ROC Curve: Off-Target Prediction")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.show()

# Print summary statistics
print(f"\n{'='*50}")
print(f"ROC AUC Score: {roc_auc:.4f}")
print(f"Number of thresholds tested: {len(thresholds)}")

# Find some useful threshold points
print(f"\n{'='*50}")
print("Sample Threshold Analysis:")
print(f"{'Threshold':<12} {'TPR':<8} {'FPR':<8}")
print("-" * 30)

# Show a few thresholds
indices = [0, len(thresholds)//4, len(thresholds)//2, 3*len(thresholds)//4, -1]
for i in indices:
    if i < len(thresholds):
        print(f"{thresholds[i]:<12.4f} {tpr[i]:<8.4f} {fpr[i]:<8.4f}")

# Save as PNG
print(f"\n{'='*50}")
print("Saving PNG version...")
mplplt.figure(figsize=(8, 6))
mplplt.plot(fpr, tpr, linewidth=2, label=f'CCLMoff (AUC = {roc_auc:.3f})')
mplplt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (AUC = 0.500)')
mplplt.xlabel('False Positive Rate', fontsize=12)
mplplt.ylabel('True Positive Rate', fontsize=12)
mplplt.title('ROC Curve: Off-Target Prediction', fontsize=14)
mplplt.legend(loc='lower right')
mplplt.grid(True, alpha=0.3)
mplplt.xlim([0, 1])
mplplt.ylim([0, 1])
mplplt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
print("Saved to: roc_curve.png")
