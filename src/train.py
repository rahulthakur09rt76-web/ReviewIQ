"""
ReviewIQ – Model Training
Trains both LSTM (Keras) and DistilBERT (PyTorch) models.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from transformers import DistilBertTokenizer
from src.model import ReviewDataset


class LSTMTrainer:
    """Handles LSTM model training with Keras."""

    def __init__(self,
                 model,
                 epochs: int = 5,
                 batch_size: int = 64,
                 patience: int = 2):
        self.model = model
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.history = None

    def train(self, X_train, y_train, X_val, y_val):
        """Train the LSTM model."""
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=self.patience,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                'models/lstm_best.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]

        print("🔄 Training LSTM model...")
        print(f"   Epochs: {self.epochs} | Batch: {self.batch_size}")
        print("=" * 60)

        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=callbacks,
            verbose=1
        )

        best_val_acc = max(self.history.history['val_accuracy'])
        print(f"\n✅ LSTM Training complete!")
        print(f"🎯 Best Val Accuracy: {best_val_acc:.4f} "
              f"({best_val_acc*100:.2f}%)")
        return self.history

    def get_history(self):
        return self.history.history if self.history else None


class DistilBERTTrainer:
    """Handles DistilBERT fine-tuning with PyTorch."""

    def __init__(self,
                 model,
                 device,
                 epochs: int = 3,
                 batch_size: int = 32,
                 learning_rate: float = 2e-5,
                 max_len: int = 128,
                 train_size: int = 20000,
                 val_size: int = 5000):
        self.model = model
        self.device = device
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.max_len = max_len
        self.train_size = train_size
        self.val_size = val_size
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc':  [], 'val_acc':  []
        }

    def train(self, X_train, y_train, X_val, y_val):
        """Fine-tune DistilBERT."""
        # Load tokenizer
        print("🔄 Loading DistilBERT tokenizer...")
        tokenizer = DistilBertTokenizer.from_pretrained(
            'distilbert-base-uncased'
        )

        # Use subset for speed
        X_tr = X_train[:self.train_size]
        y_tr = y_train[:self.train_size]
        X_vl = X_val[:self.val_size]
        y_vl = y_val[:self.val_size]

        # Create datasets
        train_dataset = ReviewDataset(X_tr, y_tr, tokenizer, self.max_len)
        val_dataset   = ReviewDataset(X_vl, y_vl, tokenizer, self.max_len)

        train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader   = DataLoader(
            val_dataset,   batch_size=self.batch_size)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.learning_rate)

        print(f"🔄 Training DistilBERT...")
        print(f"   Epochs: {self.epochs} | Batch: {self.batch_size} | "
              f"LR: {self.learning_rate}")
        print("=" * 60)

        for epoch in range(self.epochs):
            # ── Train ──
            self.model.train()
            train_loss, train_correct, train_total = 0, 0, 0

            for batch_idx, (batch, labels) in enumerate(train_loader):
                batch  = {k: v.to(self.device) for k, v in batch.items()}
                labels = labels.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(**batch, labels=labels)
                loss = outputs.loss
                loss.backward()
                optimizer.step()

                train_loss    += loss.item()
                preds          = outputs.logits.argmax(dim=1)
                train_correct += (preds == labels).sum().item()
                train_total   += labels.size(0)

                if batch_idx % 100 == 0:
                    print(f"  Epoch {epoch+1} | "
                          f"Batch {batch_idx}/{len(train_loader)} | "
                          f"Loss: {loss.item():.4f}")

            # ── Validate ──
            self.model.eval()
            val_loss, val_correct, val_total = 0, 0, 0

            with torch.no_grad():
                for batch, labels in val_loader:
                    batch  = {k: v.to(self.device) for k, v in batch.items()}
                    labels = labels.to(self.device)
                    outputs = self.model(**batch, labels=labels)
                    val_loss    += outputs.loss.item()
                    preds        = outputs.logits.argmax(dim=1)
                    val_correct += (preds == labels).sum().item()
                    val_total   += labels.size(0)

            # Record history
            t_acc  = train_correct / train_total
            v_acc  = val_correct   / val_total
            t_loss = train_loss    / len(train_loader)
            v_loss = val_loss      / len(val_loader)

            self.history['train_acc'].append(t_acc)
            self.history['val_acc'].append(v_acc)
            self.history['train_loss'].append(t_loss)
            self.history['val_loss'].append(v_loss)

            print(f"\n📊 Epoch {epoch+1}/{self.epochs}")
            print(f"   Train Loss: {t_loss:.4f} | Train Acc: {t_acc:.4f}")
            print(f"   Val Loss:   {v_loss:.4f} | Val Acc:   {v_acc:.4f}")
            print("=" * 60)

        best_val = max(self.history['val_acc'])
        print(f"\n✅ DistilBERT Training complete!")
        print(f"🎯 Best Val Accuracy: {best_val:.4f} ({best_val*100:.2f}%)")

        # Save model
        self.model.save_pretrained('models/distilbert_reviewiq')
        tokenizer.save_pretrained('models/distilbert_reviewiq')
        print("✅ DistilBERT model saved!")

        return self.history

    def get_history(self):
        return self.history


if __name__ == "__main__":
    print("Train module loaded successfully!")
