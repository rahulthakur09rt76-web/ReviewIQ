"""
ReviewIQ – Deep Learning Models
LSTM from scratch (Keras) + DistilBERT fine-tuning (PyTorch).
"""

import torch
import torch.nn as nn
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Embedding, LSTM, Dense,
                                      Dropout, BatchNormalization,
                                      Bidirectional)
from transformers import DistilBertForSequenceClassification
from torch.utils.data import Dataset


# ── LSTM Model (Keras) ────────────────────────────────────
class LSTMModel:
    """Bidirectional LSTM with BatchNorm and Dropout."""

    def __init__(self,
                 vocab_size: int = 20000,
                 embedding_dim: int = 128,
                 max_len: int = 128,
                 learning_rate: float = 0.0001):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_len = max_len
        self.learning_rate = learning_rate
        self.model = None

    def build(self):
        """Build and compile the LSTM model."""
        self.model = Sequential([
            Embedding(self.vocab_size,
                      self.embedding_dim,
                      input_length=self.max_len),

            # First Bidirectional LSTM
            Bidirectional(LSTM(128, return_sequences=True)),
            Dropout(0.3),

            # Second Bidirectional LSTM
            Bidirectional(LSTM(64)),
            BatchNormalization(),
            Dropout(0.3),

            # Dense layers
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),

            # Output
            Dense(1, activation='sigmoid')
        ])

        self.model.compile(
            optimizer=tf.keras.optimizers.AdamW(
                learning_rate=self.learning_rate
            ),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        print("✅ LSTM model built!")
        self.model.summary()
        return self.model

    def get_model(self):
        if self.model is None:
            self.build()
        return self.model


# ── DistilBERT Dataset (PyTorch) ──────────────────────────
class ReviewDataset(Dataset):
    """PyTorch Dataset for DistilBERT fine-tuning."""

    def __init__(self, texts, labels, tokenizer, max_len: int = 128):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding='max_length',
            max_length=max_len,
            return_tensors='pt'
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        return item, self.labels[idx]


# ── DistilBERT Model (PyTorch) ────────────────────────────
class DistilBERTModel:
    """DistilBERT fine-tuned for binary sentiment classification."""

    def __init__(self,
                 model_name: str = 'distilbert-base-uncased',
                 num_labels: int = 2,
                 learning_rate: float = 2e-5):
        self.model_name = model_name
        self.num_labels = num_labels
        self.learning_rate = learning_rate
        self.model = None
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )

    def build(self):
        """Load pretrained DistilBERT and move to device."""
        print(f"🔄 Loading {self.model_name}...")
        self.model = DistilBertForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels
        )
        self.model = self.model.to(self.device)
        print(f"✅ DistilBERT ready on {self.device}!")
        return self.model

    def get_model(self):
        if self.model is None:
            self.build()
        return self.model

    def get_optimizer(self):
        """Return AdamW optimizer for fine-tuning."""
        return torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate
        )


if __name__ == "__main__":
    # Test LSTM
    lstm = LSTMModel()
    lstm.build()

    # Test DistilBERT
    bert = DistilBERTModel()
    bert.build()
    print(f"Device: {bert.device}")
