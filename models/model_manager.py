"""
Model utilities for ReviewIQ
Handles loading, saving, and managing trained models.
"""

import os
import torch
import pickle
from pathlib import Path


class ModelManager:
    """Manage model artifacts and checkpoints."""
    
    def __init__(self, models_dir="models"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
    
    def save_lstm_model(self, model, name="lstm_model.pth"):
        """Save LSTM model checkpoint."""
        path = self.models_dir / name
        torch.save(model.state_dict(), path)
        print(f"✓ LSTM model saved to {path}")
    
    def load_lstm_model(self, name="lstm_model.pth"):
        """Load LSTM model checkpoint."""
        path = self.models_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Model not found at {path}")
        return torch.load(path)
    
    def save_tokenizer(self, tokenizer, name="tokenizer.pkl"):
        """Save tokenizer object."""
        path = self.models_dir / name
        with open(path, 'wb') as f:
            pickle.dump(tokenizer, f)
        print(f"✓ Tokenizer saved to {path}")
    
    def load_tokenizer(self, name="tokenizer.pkl"):
        """Load tokenizer object."""
        path = self.models_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Tokenizer not found at {path}")
        with open(path, 'rb') as f:
            return pickle.load(f)
    
    def list_models(self):
        """List all saved models in directory."""
        models = list(self.models_dir.glob("*.pth")) + list(self.models_dir.glob("*.pkl"))
        return [m.name for m in models]


if __name__ == "__main__":
    manager = ModelManager()
    print("Model Manager initialized")
    print(f"Models directory: {manager.models_dir}")
    print(f"Existing models: {manager.list_models()}")
