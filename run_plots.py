"""
Run evaluation and generate all visualizations
Place this file in the project root directory
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Now import and run
from evaluation.run_evaluation import ComprehensiveEvaluator
import argparse

def main():
    parser = argparse.ArgumentParser(description='Generate all visualization plots')
    parser.add_argument('--samples', type=int, default=100, help='Number of test samples')
    parser.add_argument('--config', type=str, default='config/config.yaml', help='Config file path')
    parser.add_argument('--checkpoint', type=str, default=None, help='Model checkpoint path')
    
    args = parser.parse_args()
    
    print("🚀 Starting visualization generation...")
    print(f"📊 Samples: {args.samples}")
    print(f"⚙️  Config: {args.config}")
    
    # Initialize evaluator
    evaluator = ComprehensiveEvaluator(args.config, args.checkpoint)
    
    # Run evaluation and generate plots
    results = evaluator.evaluate_with_visualizations(
        num_samples=args.samples,
        save_results=True
    )
    
    print("\n" + "="*70)
    print("✅ SUCCESS! All visualizations generated!")
    print("="*70)
    print(f"📊 Plots saved to: outputs/visualizations/")
    print(f"💾 Results saved to: outputs/evaluation_results.json")
    print("\nGenerated plots:")
    print("  1. rouge_vs_bias_tradeoff.png")
    print("  2. bias_amplification_bar.png")
    print("  3. bias_heatmap_before_after.png")
    print("  4. per_bias_reduction_bar.png")
    print("  5. ablation_contribution_bar.png")
    print("="*70)

if __name__ == '__main__':
    main()