"""
Visualization utilities for bias mitigation analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import json

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11


class BiasVisualizer:
    """
    Create comprehensive visualizations for bias mitigation analysis
    """
    
    def __init__(self, output_dir: str = "outputs/visualizations"):
        """
        Initialize visualizer
        
        Args:
            output_dir: Directory to save visualizations
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Color schemes
        self.bias_colors = {
            'gender': '#FF6B6B',
            'political': '#4ECDC4',
            'cultural': '#95E1D3',
            'stereotype': '#F38181'
        }
        
        self.stage_colors = {
            'before': '#E74C3C',
            'after': '#2ECC71'
        }
    
    def plot_rouge_vs_bias_tradeoff(
        self,
        rouge_scores: List[float],
        bias_reductions: List[float],
        save_name: str = "rouge_vs_bias_tradeoff.png"
    ):
        """
        Plot ROUGE vs Bias Reduction trade-off curve
        
        Args:
            rouge_scores: List of ROUGE-L scores
            bias_reductions: List of bias reduction percentages
            save_name: Filename to save
        """
        plt.figure(figsize=(10, 8))
        
        # Create scatter plot
        plt.scatter(bias_reductions, rouge_scores, 
                   alpha=0.6, s=100, c='#3498DB', edgecolors='black', linewidth=1.5)
        
        # Add trend line
        z = np.polyfit(bias_reductions, rouge_scores, 2)
        p = np.poly1d(z)
        x_trend = np.linspace(min(bias_reductions), max(bias_reductions), 100)
        plt.plot(x_trend, p(x_trend), "r--", alpha=0.8, linewidth=2, label='Trend Line')
        
        # Styling
        plt.xlabel('Bias Reduction (%)', fontsize=14, fontweight='bold')
        plt.ylabel('ROUGE-L Score', fontsize=14, fontweight='bold')
        plt.title('ROUGE vs Bias Reduction Trade-off Curve', 
                 fontsize=16, fontweight='bold', pad=20)
        
        # Add grid
        plt.grid(True, alpha=0.3, linestyle='--')
        
        # Add optimal region shading
        plt.axhspan(0.3, 1.0, alpha=0.1, color='green', label='High Quality Region')
        plt.axvspan(40, 100, alpha=0.1, color='blue', label='High Reduction Region')
        
        plt.legend(loc='best', fontsize=11)
        plt.tight_layout()
        
        # Save
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Saved: {save_path}")
        plt.close()
    
    def plot_bias_amplification_bar(
        self,
        amplification_data: Dict[str, float],
        save_name: str = "bias_amplification_bar.png"
    ):
        """
        Plot bias amplification bar chart
        
        Args:
            amplification_data: Dict of {bias_type: amplification_factor}
            save_name: Filename to save
        """
        plt.figure(figsize=(10, 6))
        
        bias_types = list(amplification_data.keys())
        amplifications = list(amplification_data.values())
        
        # Create color list based on amplification (red if positive, green if negative)
        colors = ['#E74C3C' if x > 0 else '#2ECC71' for x in amplifications]
        
        # Create bars
        bars = plt.bar(bias_types, amplifications, color=colors, 
                      edgecolor='black', linewidth=1.5, alpha=0.8)
        
        # Add value labels on bars
        for i, (bar, val) in enumerate(zip(bars, amplifications)):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.2f}x',
                    ha='center', va='bottom' if height > 0 else 'top',
                    fontweight='bold', fontsize=11)
        
        # Add horizontal line at y=0
        plt.axhline(y=0, color='black', linestyle='-', linewidth=2)
        
        # Add reference line at y=1 (no change)
        plt.axhline(y=1, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='Baseline (No Change)')
        
        # Styling
        plt.xlabel('Bias Type', fontsize=14, fontweight='bold')
        plt.ylabel('Amplification Factor', fontsize=14, fontweight='bold')
        plt.title('Bias Amplification Analysis\n(Values < 1 indicate reduction)', 
                 fontsize=16, fontweight='bold', pad=20)
        
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3, axis='y', linestyle='--')
        plt.legend(loc='best')
        plt.tight_layout()
        
        # Save
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Saved: {save_path}")
        plt.close()
    
    def plot_bias_heatmap_comparison(
        self,
        before_scores: Dict[str, List[float]],
        after_scores: Dict[str, List[float]],
        save_name: str = "bias_heatmap_before_after.png"
    ):
        """
        Plot bias heatmap before vs after mitigation
        
        Args:
            before_scores: Dict of {bias_type: [scores for samples]}
            after_scores: Dict of {bias_type: [scores for samples]}
            save_name: Filename to save
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Prepare data
        bias_types = list(before_scores.keys())
        
        # Convert to matrix format
        before_matrix = np.array([before_scores[bt] for bt in bias_types])
        after_matrix = np.array([after_scores[bt] for bt in bias_types])
        
        # Plot Before
        sns.heatmap(before_matrix, ax=axes[0], cmap='Reds', 
                   xticklabels=[f'Sample {i+1}' for i in range(before_matrix.shape[1])],
                   yticklabels=bias_types, cbar_kws={'label': 'Bias Score'},
                   vmin=0, vmax=1, annot=False, fmt='.2f', linewidths=0.5)
        axes[0].set_title('Before Mitigation', fontsize=14, fontweight='bold', pad=15)
        axes[0].set_xlabel('Samples', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Bias Type', fontsize=12, fontweight='bold')
        
        # Plot After
        sns.heatmap(after_matrix, ax=axes[1], cmap='Greens',
                   xticklabels=[f'Sample {i+1}' for i in range(after_matrix.shape[1])],
                   yticklabels=bias_types, cbar_kws={'label': 'Bias Score'},
                   vmin=0, vmax=1, annot=False, fmt='.2f', linewidths=0.5)
        axes[1].set_title('After Mitigation', fontsize=14, fontweight='bold', pad=15)
        axes[1].set_xlabel('Samples', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('', fontsize=12)
        
        plt.suptitle('Bias Heatmap: Before vs After Mitigation', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        # Save
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Saved: {save_path}")
        plt.close()
    
    def plot_per_bias_reduction_bar(
        self,
        reduction_data: Dict[str, float],
        save_name: str = "per_bias_reduction_bar.png"
    ):
        """
        Plot per-bias type reduction bar chart
        
        Args:
            reduction_data: Dict of {bias_type: reduction_percentage}
            save_name: Filename to save
        """
        plt.figure(figsize=(10, 6))
        
        bias_types = list(reduction_data.keys())
        reductions = list(reduction_data.values())
        
        # Sort by reduction
        sorted_indices = np.argsort(reductions)[::-1]
        bias_types = [bias_types[i] for i in sorted_indices]
        reductions = [reductions[i] for i in sorted_indices]
        
        # Color gradient based on reduction
        colors = plt.cm.RdYlGn(np.array(reductions) / 100)
        
        # Create bars
        bars = plt.barh(bias_types, reductions, color=colors, 
                       edgecolor='black', linewidth=1.5, alpha=0.9)
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, reductions)):
            width = bar.get_width()
            plt.text(width + 2, bar.get_y() + bar.get_height()/2.,
                    f'{val:.1f}%',
                    ha='left', va='center',
                    fontweight='bold', fontsize=11)
        
        # Add reference lines
        plt.axvline(x=50, color='orange', linestyle='--', linewidth=2, 
                   alpha=0.7, label='50% Reduction Target')
        plt.axvline(x=70, color='green', linestyle='--', linewidth=2, 
                   alpha=0.7, label='70% Excellent Target')
        
        # Styling
        plt.xlabel('Bias Reduction (%)', fontsize=14, fontweight='bold')
        plt.ylabel('Bias Type', fontsize=14, fontweight='bold')
        plt.title('Per-Bias Type Reduction Analysis', 
                 fontsize=16, fontweight='bold', pad=20)
        
        plt.grid(True, alpha=0.3, axis='x', linestyle='--')
        plt.legend(loc='lower right', fontsize=10)
        plt.xlim(0, 100)
        plt.tight_layout()
        
        # Save
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Saved: {save_path}")
        plt.close()
    
    def plot_ablation_contribution(
        self,
        ablation_data: Dict[str, float],
        save_name: str = "ablation_contribution_bar.png"
    ):
        """
        Plot ablation study showing contribution of each technique
        
        Args:
            ablation_data: Dict of {technique: contribution_score}
            save_name: Filename to save
        """
        plt.figure(figsize=(12, 7))
        
        techniques = list(ablation_data.keys())
        contributions = list(ablation_data.values())
        
        # Sort by contribution
        sorted_indices = np.argsort(contributions)[::-1]
        techniques = [techniques[i] for i in sorted_indices]
        contributions = [contributions[i] for i in sorted_indices]
        
        # Color scheme
        colors = ['#3498DB', '#E74C3C', '#2ECC71', '#F39C12', '#9B59B6'][:len(techniques)]
        
        # Create bars
        bars = plt.bar(techniques, contributions, color=colors, 
                      edgecolor='black', linewidth=2, alpha=0.85)
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, contributions)):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.2f}',
                    ha='center', va='bottom',
                    fontweight='bold', fontsize=12)
        
        # Add cumulative line
        cumulative = np.cumsum(contributions)
        ax2 = plt.twinx()
        ax2.plot(range(len(techniques)), cumulative, 'ro-', 
                linewidth=3, markersize=10, alpha=0.7, label='Cumulative')
        ax2.set_ylabel('Cumulative Contribution', fontsize=12, fontweight='bold')
        ax2.legend(loc='upper right')
        
        # Styling
        plt.xlabel('Mitigation Technique', fontsize=14, fontweight='bold')
        plt.ylabel('Contribution Score', fontsize=14, fontweight='bold')
        plt.title('Ablation Study: Contribution of Each Mitigation Technique', 
                 fontsize=16, fontweight='bold', pad=20)
        
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3, axis='y', linestyle='--')
        plt.tight_layout()
        
        # Save
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Saved: {save_path}")
        plt.close()
    
    def create_all_visualizations(self, results_data: Dict):
        """
        Create all visualizations from results data
        
        Args:
            results_data: Dictionary containing all evaluation results
        """
        print("\n" + "="*70)
        print("📊 Creating All Visualizations")
        print("="*70)
        
        # 1. ROUGE vs Bias Reduction
        if 'rouge_scores' in results_data and 'bias_reductions' in results_data:
            print("\n1️⃣ Creating ROUGE vs Bias Reduction Trade-off Curve...")
            self.plot_rouge_vs_bias_tradeoff(
                results_data['rouge_scores'],
                results_data['bias_reductions']
            )
        
        # 2. Bias Amplification
        if 'amplification_data' in results_data:
            print("\n2️⃣ Creating Bias Amplification Bar Chart...")
            self.plot_bias_amplification_bar(
                results_data['amplification_data']
            )
        
        # 3. Bias Heatmap
        if 'before_scores' in results_data and 'after_scores' in results_data:
            print("\n3️⃣ Creating Bias Heatmap Before vs After...")
            self.plot_bias_heatmap_comparison(
                results_data['before_scores'],
                results_data['after_scores']
            )
        
        # 4. Per-Bias Reduction
        if 'per_bias_reduction' in results_data:
            print("\n4️⃣ Creating Per-Bias Reduction Bar Chart...")
            self.plot_per_bias_reduction_bar(
                results_data['per_bias_reduction']
            )
        
        # 5. Ablation Study
        if 'ablation_data' in results_data:
            print("\n5️⃣ Creating Ablation Contribution Bar Chart...")
            self.plot_ablation_contribution(
                results_data['ablation_data']
            )
        
        print("\n" + "="*70)
        print(f"✅ All visualizations saved to: {self.output_dir}")
        print("="*70)