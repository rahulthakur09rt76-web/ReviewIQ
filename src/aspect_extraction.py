"""
ReviewIQ – Aspect-Based Sentiment Analysis
Extracts sentiment scores for Quality, Price, Packaging, Taste/Smell.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


class AspectExtractor:
    """
    Extracts aspect-level sentiment from product reviews.
    Aspects: Quality, Price, Packaging, Taste/Smell
    """

    ASPECTS = {
        'Quality': [
            'quality', 'fresh', 'good', 'bad', 'excellent', 'poor',
            'great', 'awful', 'best', 'worst', 'amazing', 'terrible',
            'perfect', 'inferior', 'superior', 'fine', 'mediocre'
        ],
        'Price': [
            'price', 'expensive', 'cheap', 'cost', 'worth', 'value',
            'affordable', 'overpriced', 'money', 'deal', 'pricey',
            'reasonable', 'budget', 'costly', 'economical', 'bargain'
        ],
        'Packaging': [
            'package', 'packaging', 'box', 'container', 'bag',
            'sealed', 'broken', 'damaged', 'wrapped', 'bottle',
            'jar', 'leaking', 'intact', 'crushed', 'well-packed'
        ],
        'Taste': [
            'taste', 'flavor', 'delicious', 'smell', 'sweet', 'sour',
            'bitter', 'yummy', 'disgusting', 'bland', 'rich', 'awful',
            'fresh', 'stale', 'savory', 'spicy', 'mild', 'strong'
        ]
    }

    def __init__(self, model=None):
        """
        model: optional trained Keras model for sentiment prediction.
               If None, uses the labeled Sentiment column directly.
        """
        self.model = model

    # ── Single Review Aspect Detection ───────────────────
    def detect_aspects(self, text: str) -> list:
        """Return list of aspects mentioned in a review."""
        text_lower = text.lower()
        found = []
        for aspect, keywords in self.ASPECTS.items():
            if any(kw in text_lower for kw in keywords):
                found.append(aspect)
        return found

    # ── Product Analysis ──────────────────────────────────
    def analyze_product(self, product_id: str,
                        df: pd.DataFrame) -> dict:
        """
        Analyze all reviews for a given product.
        Returns overall sentiment + per-aspect breakdown.
        """
        product_df = df[df['ProductId'] == product_id].copy()

        if len(product_df) == 0:
            print(f"❌ Product '{product_id}' not found!")
            return None

        total         = len(product_df)
        overall_pos   = (product_df['Sentiment'] == 1).sum()
        overall_pct   = round(overall_pos / total * 100, 1)

        # Per-aspect scores
        aspect_scores = {}
        aspect_counts = {}

        for aspect, keywords in self.ASPECTS.items():
            mask = product_df['Text'].str.lower().apply(
                lambda t: any(kw in t for kw in keywords)
            )
            aspect_df = product_df[mask]

            if len(aspect_df) > 0:
                pos = (aspect_df['Sentiment'] == 1).sum()
                aspect_scores[aspect] = round(
                    pos / len(aspect_df) * 100, 1)
                aspect_counts[aspect] = len(aspect_df)
            else:
                aspect_scores[aspect] = None
                aspect_counts[aspect] = 0

        # Recommendation
        if overall_pct >= 75:
            recommendation = "✅ RECOMMENDED"
        elif overall_pct >= 50:
            recommendation = "⚠️  MIXED REVIEWS"
        else:
            recommendation = "❌ NOT RECOMMENDED"

        return {
            'product_id':       product_id,
            'total_reviews':    total,
            'overall_positive': overall_pct,
            'recommendation':   recommendation,
            'aspect_scores':    aspect_scores,
            'aspect_counts':    aspect_counts
        }

    # ── Visualize Product ─────────────────────────────────
    def visualize_product(self, product_id: str,
                          df: pd.DataFrame,
                          save_path: str = None):
        """Create aspect + overall sentiment charts for a product."""
        result = self.analyze_product(product_id, df)
        if not result:
            return

        # Filter aspects with data
        aspects_data = {
            k: v for k, v in result['aspect_scores'].items()
            if v is not None
        }

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # ── Aspect Bar Chart ──
        colors = [
            '#2ecc71' if v >= 70 else
            '#e67e22' if v >= 50 else
            '#e74c3c'
            for v in aspects_data.values()
        ]
        bars = axes[0].barh(
            list(aspects_data.keys()),
            list(aspects_data.values()),
            color=colors
        )
        axes[0].set_xlim(0, 100)
        axes[0].set_xlabel('Positive %')
        axes[0].set_title(
            f'Aspect Sentiment — {product_id}',
            fontweight='bold'
        )
        axes[0].axvline(
            x=70, color='gray', linestyle='--',
            alpha=0.5, label='70% threshold'
        )
        axes[0].legend()
        for bar, val in zip(bars, aspects_data.values()):
            axes[0].text(
                val + 1,
                bar.get_y() + bar.get_height() / 2,
                f'{val}%', va='center', fontweight='bold'
            )

        # ── Pie Chart Overall ──
        pos = result['overall_positive']
        neg = 100 - pos
        axes[1].pie(
            [pos, neg],
            labels=['Positive', 'Negative'],
            colors=['#2ecc71', '#e74c3c'],
            autopct='%1.1f%%',
            startangle=90,
            wedgeprops={'edgecolor': 'white', 'linewidth': 2}
        )
        axes[1].set_title(
            f"Overall Sentiment\n({result['total_reviews']} reviews)",
            fontweight='bold'
        )

        plt.suptitle(
            f"ReviewIQ — Product Intelligence\n"
            f"{result['recommendation']}",
            fontsize=14, fontweight='bold'
        )
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Chart saved to {save_path}")
        plt.show()

        # Print summary
        print(f"\n{'='*60}")
        print(f"📦 Product:          {result['product_id']}")
        print(f"📊 Total Reviews:    {result['total_reviews']}")
        print(f"😊 Overall Positive: {result['overall_positive']}%")
        print(f"📋 Recommendation:   {result['recommendation']}")
        print(f"\n📋 Aspect Breakdown:")
        for aspect, score in result['aspect_scores'].items():
            if score is not None:
                count = result['aspect_counts'][aspect]
                bar   = '█' * int(score / 5)
                print(f"   {aspect:<12}: {score:>5}%  "
                      f"{bar}  ({count} reviews)")
        print(f"{'='*60}")

        return result

    # ── Batch Analysis ────────────────────────────────────
    def analyze_top_products(self, df: pd.DataFrame,
                              n: int = 5) -> pd.DataFrame:
        """Analyze top N most reviewed products."""
        top_products = df['ProductId'].value_counts().head(n).index
        results = []

        print(f"🔄 Analyzing top {n} products...")
        for pid in top_products:
            result = self.analyze_product(pid, df)
            if result:
                row = {
                    'ProductId':        result['product_id'],
                    'Total Reviews':    result['total_reviews'],
                    'Overall Positive': result['overall_positive'],
                    'Recommendation':   result['recommendation'],
                }
                for aspect, score in result['aspect_scores'].items():
                    row[aspect] = score
                results.append(row)

        df_results = pd.DataFrame(results)
        print(f"\n✅ Analysis complete for {len(df_results)} products!")
        print(df_results.to_string(index=False))
        return df_results


if __name__ == "__main__":
    print("AspectExtractor module loaded successfully!")
