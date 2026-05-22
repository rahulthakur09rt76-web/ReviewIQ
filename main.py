"""
ReviewIQ – AI-Powered Review Intelligence System
Main entry point — runs the full pipeline.

Usage:
    python main.py                    # Full pipeline
    python main.py --mode evaluate    # Only evaluate
    python main.py --mode analyze     # Only aspect analysis
    python main.py --product B007JFMH8M  # Analyze specific product
"""

import argparse
import os
import torch
import matplotlib.pyplot as plt

from src.data_loader import DataLoader
from src.preprocessing import Preprocessor
from src.model import LSTMModel, DistilBERTModel
from src.train import LSTMTrainer, DistilBERTTrainer
from src.evaluate import Evaluator
from src.aspect_extraction import AspectExtractor


# ── Config ────────────────────────────────────────────────
CONFIG = {
    # Data
    'sample_size':   100000,
    'random_state':  42,

    # Preprocessing
    'vocab_size':    20000,
    'max_len':       128,

    # Training
    'lstm_epochs':   5,
    'bert_epochs':   3,
    'batch_size':    64,
    'learning_rate': 0.0001,
    'bert_lr':       2e-5,

    # Paths
    'models_dir':    'models/',
    'plots_dir':     'plots/',
}


def setup_dirs():
    """Create output directories if they don't exist."""
    for d in [CONFIG['models_dir'], CONFIG['plots_dir']]:
        os.makedirs(d, exist_ok=True)
    print("✅ Directories ready!")


def run_full_pipeline():
    """Run the complete ReviewIQ pipeline."""

    print("=" * 60)
    print("🚀 ReviewIQ — AI-Powered Review Intelligence System")
    print("=" * 60)

    setup_dirs()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Device: {device}")

    # ── Step 1: Load Data ─────────────────────────────────
    print("\n📂 STEP 1: Loading Dataset...")
    print("-" * 40)
    loader = DataLoader(
        sample_size=CONFIG['sample_size'],
        random_state=CONFIG['random_state']
    )
    df = loader.run()

    # ── Step 2: Preprocess ────────────────────────────────
    print("\n🔧 STEP 2: Preprocessing...")
    print("-" * 40)
    preprocessor = Preprocessor(
        vocab_size=CONFIG['vocab_size'],
        max_len=CONFIG['max_len'],
        random_state=CONFIG['random_state']
    )
    (X_train_seq, X_val_seq, X_test_seq,
     y_train, y_val, y_test,
     X_train_raw, X_val_raw, X_test_raw) = preprocessor.run(df)

    # ── Step 3a: LSTM Model ───────────────────────────────
    print("\n🧠 STEP 3a: Building & Training LSTM...")
    print("-" * 40)
    lstm_builder = LSTMModel(
        vocab_size=CONFIG['vocab_size'],
        max_len=CONFIG['max_len'],
        learning_rate=CONFIG['learning_rate']
    )
    lstm_model = lstm_builder.build()

    lstm_trainer = LSTMTrainer(
        model=lstm_model,
        epochs=CONFIG['lstm_epochs'],
        batch_size=CONFIG['batch_size']
    )
    lstm_history = lstm_trainer.train(
        X_train_seq, y_train,
        X_val_seq,   y_val
    )

    # ── Step 3b: DistilBERT Model ─────────────────────────
    print("\n🤖 STEP 3b: Fine-tuning DistilBERT...")
    print("-" * 40)
    bert_builder = DistilBERTModel(learning_rate=CONFIG['bert_lr'])
    bert_model   = bert_builder.build()

    bert_trainer = DistilBERTTrainer(
        model=bert_model,
        device=device,
        epochs=CONFIG['bert_epochs'],
        batch_size=CONFIG['batch_size'],
        learning_rate=CONFIG['bert_lr']
    )
    bert_history = bert_trainer.train(
        X_train_raw, y_train,
        X_val_raw,   y_val
    )

    # ── Step 4: Plot Training History ────────────────────
    print("\n📊 STEP 4: Plotting Training History...")
    print("-" * 40)
    evaluator = Evaluator(model=lstm_model)
    evaluator.plot_history(
        lstm_history.history,
        title='LSTM',
        save_path=f"{CONFIG['plots_dir']}lstm_history.png"
    )

    # ── Step 5: Evaluate ─────────────────────────────────
    print("\n📈 STEP 5: Evaluating Model...")
    print("-" * 40)
    metrics = evaluator.run(
        X_test_seq, y_test,
        X_test_raw=X_test_raw,
        save_dir=CONFIG['plots_dir']
    )

    # ── Step 6: Aspect Analysis ───────────────────────────
    print("\n🔍 STEP 6: Aspect-Based Analysis...")
    print("-" * 40)
    extractor = AspectExtractor()
    df_results = extractor.analyze_top_products(df, n=5)
    df_results.to_csv(
        f"{CONFIG['plots_dir']}product_analysis.csv",
        index=False
    )

    # ── Final Summary ─────────────────────────────────────
    print("\n" + "=" * 60)
    print("🎉 REVIEWIQ PIPELINE COMPLETE!")
    print("=" * 60)
    print(f"""
📊 MODEL RESULTS:
   🎯 Test Accuracy: {metrics['test_accuracy']:.4f} ({metrics['test_accuracy']*100:.2f}%)
   🎯 F1 Score:      {metrics['f1_score']:.4f}
   🎯 ROC AUC:       {metrics['roc_auc']:.4f}

⚙️  BEST HYPERPARAMETERS:
   📌 Learning Rate: {CONFIG['learning_rate']}
   📌 Batch Size:    {CONFIG['batch_size']}
   📌 Optimizer:     AdamW
   📌 Max Length:    {CONFIG['max_len']} tokens

🖥️  HARDWARE:
   📌 Device:    {device}
   📌 Framework: TensorFlow/Keras + PyTorch
   📌 Dataset:   {CONFIG['sample_size']:,} reviews

📁 OUTPUTS SAVED:
   📌 models/lstm_best.h5
   📌 models/distilbert_reviewiq/
   📌 plots/lstm_history.png
   📌 plots/confusion_matrix.png
   📌 plots/roc_curve.png
   📌 plots/product_analysis.csv
""")


def analyze_product(product_id: str):
    """Analyze a specific product by ID."""
    setup_dirs()  # ← rregullimi: krijon plots/ automatikisht
    print(f"\n🔍 Analyzing Product: {product_id}")
    print("=" * 60)

    loader = DataLoader(sample_size=100000)
    df     = loader.run()

    extractor = AspectExtractor()
    extractor.visualize_product(
        product_id, df,
        save_path=f"plots/{product_id}_analysis.png"
    )


def evaluate_only():
    """Load saved model and evaluate on test set."""
    setup_dirs()
    print("\n📈 Evaluation Mode")
    print("=" * 60)

    import tensorflow as tf

    # Load model
    model_path = CONFIG['models_dir'] + 'lstm_best.h5'
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        print("   Run full pipeline first: python main.py")
        return

    model = tf.keras.models.load_model(model_path)
    print(f"✅ Model loaded from {model_path}")

    # Load and preprocess data
    loader       = DataLoader(sample_size=50000)
    df           = loader.run()
    preprocessor = Preprocessor()
    (X_train_seq, X_val_seq, X_test_seq,
     y_train, y_val, y_test,
     X_train_raw, X_val_raw, X_test_raw) = preprocessor.run(df)

    # Evaluate
    evaluator = Evaluator(model=model)
    evaluator.run(
        X_test_seq, y_test,
        X_test_raw=X_test_raw,
        save_dir=CONFIG['plots_dir']
    )


# ── Entry Point ───────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='ReviewIQ — AI-Powered Review Intelligence System'
    )
    parser.add_argument(
        '--mode',
        choices=['full', 'evaluate', 'analyze'],
        default='full',
        help='Pipeline mode (default: full)'
    )
    parser.add_argument(
        '--product',
        type=str,
        default=None,
        help='Product ID to analyze (e.g. B007JFMH8M)'
    )
    args = parser.parse_args()

    if args.product:
        analyze_product(args.product)
    elif args.mode == 'evaluate':
        evaluate_only()
    elif args.mode == 'analyze':
        setup_dirs()
        loader    = DataLoader(sample_size=100000)
        df        = loader.run()
        extractor = AspectExtractor()
        extractor.analyze_top_products(df, n=5)
    else:
        run_full_pipeline()
