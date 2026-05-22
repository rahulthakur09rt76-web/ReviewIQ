"""
ReviewIQ – Preprocessing & NLP Pipeline
Text cleaning, tokenization, and train/val/test split.
"""

import re
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)


class Preprocessor:
    """Handles text cleaning, tokenization, and data splitting."""

    def __init__(self,
                 vocab_size: int = 20000,
                 max_len: int = 128,
                 test_size: float = 0.30,
                 val_size: float = 0.50,
                 random_state: int = 42):
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.tokenizer = None

    # ── Text Cleaning ─────────────────────────────────────
    def clean_text(self, text: str) -> str:
        """Clean and normalize a single review text."""
        # Lowercase
        text = text.lower()
        # Remove HTML tags
        text = re.sub(r'<.*?>', ' ', text)
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', ' ', text)
        # Remove non-alphabetic characters
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text).strip()
        # Remove stopwords + lemmatize
        words = [
            self.lemmatizer.lemmatize(w)
            for w in text.split()
            if w not in self.stop_words and len(w) > 2
        ]
        return ' '.join(words)

    def clean_all(self, df):
        """Apply cleaning to entire dataset."""
        print("🔄 Cleaning text...")
        df['clean_text'] = df['Text'].apply(self.clean_text)
        df = df[df['clean_text'].str.len() > 10].reset_index(drop=True)
        print(f"✅ Cleaned {len(df):,} reviews")
        return df

    # ── Split ─────────────────────────────────────────────
    def split(self, df):
        """Split into train / validation / test sets."""
        X = df['clean_text'].values
        y = df['Sentiment'].values

        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=self.val_size,
            random_state=self.random_state,
            stratify=y_temp
        )

        print(f"✅ Split complete!")
        print(f"   🟦 Train: {len(X_train):,} | "
              f"🟨 Val: {len(X_val):,} | "
              f"🟥 Test: {len(X_test):,}")

        return X_train, X_val, X_test, y_train, y_val, y_test

    # ── Tokenization ──────────────────────────────────────
    def fit_tokenizer(self, X_train):
        """Fit Keras tokenizer on training data."""
        print("🔄 Fitting tokenizer...")
        self.tokenizer = Tokenizer(
            num_words=self.vocab_size,
            oov_token='<OOV>'
        )
        self.tokenizer.fit_on_texts(X_train)
        print(f"✅ Tokenizer fitted on {len(X_train):,} texts")

    def tokenize(self, texts):
        """Convert texts to padded sequences."""
        sequences = self.tokenizer.texts_to_sequences(texts)
        return pad_sequences(sequences, maxlen=self.max_len)

    # ── Full Pipeline ─────────────────────────────────────
    def run(self, df):
        """Full pipeline: clean → split → tokenize."""
        df = self.clean_all(df)
        X_train, X_val, X_test, y_train, y_val, y_test = self.split(df)
        self.fit_tokenizer(X_train)

        X_train_seq = self.tokenize(X_train)
        X_val_seq   = self.tokenize(X_val)
        X_test_seq  = self.tokenize(X_test)

        print("✅ Preprocessing complete!")
        return (X_train_seq, X_val_seq, X_test_seq,
                y_train, y_val, y_test,
                X_train, X_val, X_test)


if __name__ == "__main__":
    from data_loader import DataLoader
    loader = DataLoader(sample_size=10000)
    df = loader.run()
    prep = Preprocessor()
    results = prep.run(df)
    print(f"Train shape: {results[0].shape}")
