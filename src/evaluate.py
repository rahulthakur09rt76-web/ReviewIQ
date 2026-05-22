"""
ReviewIQ – Model Evaluation
Accuracy, F1, Confusion Matrix, ROC AUC, and result interpretation.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, f1_score,
                              accuracy_score)


class Evaluator:
    """Evaluates model performance on test set."""

    def __init__(self, model, threshold: float = 0.5):
        self.model = model
        self.threshold = threshold
        self.y_pred = None
        self.y_pred_prob = None

    # ── Predict ───────────────────────────────────────────
    def predict(self, X_test):
        """Run model.predict() on test set."""
        print("🔄 Running model.predict()...")
        self.y_pred_prob = self.model.predict(
            X_test, verbose=0).flatten()
        self.y_pred = (
            self.y_pred_prob >= self.threshold).astype(int)
        print(f"✅ Predictions complete! "
              f"({len(self.y_pred):,} samples)")
        return self.y_pred, self.y_pred_prob

    # ── Evaluate ──────────────────────────────────────────
    def evaluate(self, X_test, y_test):
        """Run model.evaluate() and compute all metrics."""
        # model.evaluate()
        test_loss, test_acc = self.model.evaluate(
            X_test, y_test, verbose=0)

        # model.predict()
        if self.y_pred is None:
            self.predict(X_test)

        # Metrics
        f1      = f1_score(y_test, self.y_pred)
        roc_auc = roc_auc_score(y_test, self.y_pred_prob)
        acc     = accuracy_score(y_test, self.y_pred)

        print("=" * 60)
        print("MODEL EVALUATION — TEST SET")
        print("=" * 60)
        print(f"\n📊 Test Loss:     {test_loss:.4f}")
        print(f"📊 Test Accuracy: {test_acc:.4f} "
              f"({test_acc*100:.2f}%)")
        print(f"🎯 F1 Score:      {f1:.4f}")
        print(f"🎯 ROC AUC:       {roc_auc:.4f}")
        print(f"\n{classification_report(y_test, self.y_pred, target_names=['Negative', 'Positive'])}")

        return {
            'test_loss': test_loss,
            'test_accuracy': test_acc,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'accuracy': acc
        }

    # ── Confusion Matrix ──────────────────────────────────
    def plot_confusion_matrix(self, y_test, save_path=None):
        """Plot confusion matrix."""
        cm = confusion_matrix(y_test, self.y_pred)
        plt.figure(figsize=(7, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Negative', 'Positive'],
                    yticklabels=['Negative', 'Positive'])
        plt.title('Confusion Matrix', fontweight='bold', fontsize=13)
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Confusion matrix saved to {save_path}")
        plt.show()

    # ── ROC Curve ─────────────────────────────────────────
    def plot_roc_curve(self, y_test, save_path=None):
        """Plot ROC AUC curve."""
        roc_auc = roc_auc_score(y_test, self.y_pred_prob)
        fpr, tpr, _ = roc_curve(y_test, self.y_pred_prob)

        plt.figure(figsize=(7, 5))
        plt.plot(fpr, tpr, 'b-', linewidth=2,
                 label=f'ROC AUC = {roc_auc:.4f}')
        plt.plot([0, 1], [0, 1], 'r--', linewidth=1)
        plt.title('ROC Curve', fontweight='bold', fontsize=13)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ ROC curve saved to {save_path}")
        plt.show()

    # ── Training History ──────────────────────────────────
    def plot_history(self, history, title='Model', save_path=None):
        """Plot training vs validation loss and accuracy."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Accuracy
        axes[0].plot(history['accuracy'],
                     'b-o', label='Train Accuracy')
        axes[0].plot(history['val_accuracy'],
                     'r-o', label='Val Accuracy')
        axes[0].set_title(f'{title} — Accuracy', fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Loss
        axes[1].plot(history['loss'],
                     'b-o', label='Train Loss')
        axes[1].plot(history['val_loss'],
                     'r-o', label='Val Loss')
        axes[1].set_title(f'{title} — Loss', fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.suptitle(f'ReviewIQ — {title} Training History',
                     fontsize=15, fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ History plot saved to {save_path}")
        plt.show()

    # ── Interpret Results ─────────────────────────────────
    def interpret(self, X_test_raw, y_test, n_samples: int = 5):
        """Show sample predictions with actual labels."""
        print("=" * 60)
        print("RESULT INTERPRETATION — Sample Predictions")
        print("=" * 60)

        indices = np.random.choice(len(y_test), n_samples, replace=False)
        for i, idx in enumerate(indices):
            actual    = "Positive ✅" if y_test[idx] == 1 else "Negative ❌"
            predicted = "Positive ✅" if self.y_pred[idx] == 1 else "Negative ❌"
            confidence = self.y_pred_prob[idx]
            correct   = "✓" if y_test[idx] == self.y_pred[idx] else "✗"

            print(f"\n[{i+1}] {correct} Actual: {actual} | "
                  f"Predicted: {predicted} | "
                  f"Confidence: {confidence:.2%}")
            print(f"     Text: {str(X_test_raw[idx])[:100]}...")

    # ── Full Pipeline ─────────────────────────────────────
    def run(self, X_test, y_test,
            X_test_raw=None, save_dir=''):
        """Run full evaluation pipeline."""
        metrics = self.evaluate(X_test, y_test)
        self.plot_confusion_matrix(
            y_test,
            save_path=f'{save_dir}confusion_matrix.png' if save_dir else None
        )
        self.plot_roc_curve(
            y_test,
            save_path=f'{save_dir}roc_curve.png' if save_dir else None
        )
        if X_test_raw is not None:
            self.interpret(X_test_raw, y_test)
        return metrics


if __name__ == "__main__":
    print("Evaluate module loaded successfully!")
