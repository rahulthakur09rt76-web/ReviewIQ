"""
ReviewIQ – Data Loader
Loads and labels the Amazon Fine Food Reviews dataset.
"""

import pandas as pd
import kagglehub


class DataLoader:
    """Handles loading and initial labeling of the dataset."""

    def __init__(self, sample_size: int = 100000, random_state: int = 42):
        self.sample_size = sample_size
        self.random_state = random_state
        self.df = None

    def load(self) -> pd.DataFrame:
        """Download and load the dataset from Kaggle."""
        print("🔄 Downloading dataset...")
        path = kagglehub.dataset_download("snap/amazon-fine-food-reviews")
        df_raw = pd.read_csv(f"{path}/Reviews.csv")
        print(f"✅ Loaded {len(df_raw):,} raw reviews")
        return df_raw

    def label(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create sentiment labels:
        Score 4-5 → Positive (1)
        Score 1-2 → Negative (0)
        Score 3   → Removed
        """
        df = df[df['Score'] != 3].copy()
        df['Sentiment'] = df['Score'].apply(lambda x: 1 if x >= 4 else 0)
        df = df.dropna(subset=['Text', 'Summary']).reset_index(drop=True)
        print(f"✅ Labeled: {(df['Sentiment']==1).sum():,} Positive | "
              f"{(df['Sentiment']==0).sum():,} Negative")
        return df

    def sample(self, df: pd.DataFrame) -> pd.DataFrame:
        """Take a random sample for faster training."""
        if self.sample_size and len(df) > self.sample_size:
            df = df.sample(n=self.sample_size,
                           random_state=self.random_state).reset_index(drop=True)
            print(f"✅ Sampled {len(df):,} reviews")
        return df

    def run(self) -> pd.DataFrame:
        """Full pipeline: load → label → sample."""
        df = self.load()
        df = self.label(df)
        df = self.sample(df)
        self.df = df
        return df


if __name__ == "__main__":
    loader = DataLoader(sample_size=100000)
    df = loader.run()
    print(df[['ProductId', 'Score', 'Sentiment', 'Text']].head())
