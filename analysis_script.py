"""
Cross-Environment Analysis Script
Loads metrics from all experiments and generates comprehensive comparison plots and tables.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)


class ExperimentAnalyzer:
    """Analyzes and compares RL experiments across environments and algorithms."""
    
    def __init__(self, results_base_dir: str = "results"):
        """
        Initialize analyzer.
        
        Args:
            results_base_dir: Base directory containing all experiment results
        """
        self.results_base_dir = results_base_dir
        self.environments = {
            'Acrobot-v1': 'acrobot',
            'LunarLander-v2': 'lunarlander',
            'ALE/Adventure-v5': 'adventure'
        }
        self.algorithms = ['REINFORCE', 'A2C_Separate', 'A2C_Shared', 'A2C_GAE']
        self.algo_display_names = {
            'REINFORCE': 'REINFORCE',
            'A2C_Separate': 'A2C (Separate)',
            'A2C_Shared': 'A2C (Shared)',
            'A2C_GAE': 'A2C+GAE'
        }
        self.data = {}
    
    def load_all_metrics(self):
        """Load metrics from all experiments."""
        print("Loading experiment metrics...")
        
        for env_name, env_dir in self.environments.items():
            self.data[env_name] = {}
            
            for algo in self.algorithms:
                # Map algorithm name to directory name
                algo_dir_map = {
                    'REINFORCE': 'reinforce',
                    'A2C_Separate': 'a2c_separate',
                    'A2C_Shared': 'a2c_shared',
                    'A2C_GAE': 'a2c_gae'
                }
                
                algo_dir = algo_dir_map[algo]
                metrics_file = os.path.join(
                    self.results_base_dir, 
                    env_dir, 
                    algo_dir, 
                    f"{algo_dir}_{env_name}_metrics.json"
                )
                
                if os.path.exists(metrics_file):
                    with open(metrics_file, 'r') as f:
                        self.data[env_name][algo] = json.load(f)
                    print(f"  ✓ Loaded {algo} on {env_name}")
                else:
                    print(f"  ✗ Missing {algo} on {env_name}: {metrics_file}")
        
        print("\nMetrics loading complete!\n")
    
    def create_summary_table(self, save_path: str = None):
        """
        Create comprehensive summary table of all experiments.
        
        Args:
            save_path: Path to save CSV file
        """
        print("Creating summary table...")
        
        summary_data = []
        
        for env_name in self.environments.keys():
            for algo in self.algorithms:
                if env_name in self.data and algo in self.data[env_name]:
                    metrics = self.data[env_name][algo]
                    
                    summary_data.append({
                        'Environment': env_name,
                        'Algorithm': self.algo_display_names[algo],
                        'Mean Final Reward': metrics['mean_final_reward'],
                        'Std Final Reward': metrics['std_final_reward'],
                        'Best Seed Reward': max(metrics['all_seeds_final_rewards']),
                        'Worst Seed Reward': min(metrics['all_seeds_final_rewards']),
                        'Num Episodes': metrics['num_episodes'],
                        'Num Seeds': len(metrics['seeds'])
                    })
        
        df = pd.DataFrame(summary_data)
        
        # Pivot for better readability
        pivot_mean = df.pivot(index='Algorithm', columns='Environment', values='Mean Final Reward')
        pivot_std = df.pivot(index='Algorithm', columns='Environment', values='Std Final Reward')
        
        print("\n" + "="*80)
        print("SUMMARY TABLE - Mean Final Rewards")
        print("="*80)
        print(pivot_mean.to_string())
        
        print("\n" + "="*80)
        print("SUMMARY TABLE - Standard Deviations")
        print("="*80)
        print(pivot_std.to_string())
        
        if save_path:
            # Save detailed table
            df.to_csv(save_path, index=False)
            print(f"\nDetailed summary saved to: {save_path}")
            
            # Save pivoted tables
            pivot_mean_path = save_path.replace('.csv', '_mean.csv')
            pivot_std_path = save_path.replace('.csv', '_std.csv')
            pivot_mean.to_csv(pivot_mean_path)
            pivot_std.to_csv(pivot_std_path)
            print(f"Pivoted tables saved to: {pivot_mean_path}, {pivot_std_path}")
        
        return df, pivot_mean, pivot_std
    
    def create_performance_heatmap(self, save_path: str = None):
        """
        Create heatmap showing performance across environments and algorithms.
        
        Args:
            save_path: Path to save plot
        """
        print("\nCreating performance heatmap...")
        
        # Prepare data for heatmap
        perf_data = []
        env_names = list(self.environments.keys())
        algo_names = [self.algo_display_names[a] for a in self.algorithms]
        
        for algo in self.algorithms:
            row = []
            for env_name in env_names:
                if env_name in self.data and algo in self.data[env_name]:
                    row.append(self.data[env_name][algo]['mean_final_reward'])
                else:
                    row.append(np.nan)
            perf_data.append(row)
        
        perf_array = np.array(perf_data)
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Normalize by environment (column-wise) for better visualization
        perf_normalized = perf_array.copy()
        for i in range(perf_array.shape[1]):
            col = perf_array[:, i]
            col_min, col_max = np.nanmin(col), np.nanmax(col)
            if col_max > col_min:
                perf_normalized[:, i] = (col - col_min) / (col_max - col_min)
        
        im = ax.imshow(perf_normalized, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        
        # Set ticks and labels
        ax.set_xticks(np.arange(len(env_names)))
        ax.set_yticks(np.arange(len(algo_names)))
        ax.set_xticklabels([env.split('-')[0] for env in env_names])
        ax.set_yticklabels(algo_names)
        
        # Rotate x labels
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Normalized Performance', rotation=270, labelpad=20)
        
        # Add text annotations with actual values
        for i in range(len(algo_names)):
            for j in range(len(env_names)):
                if not np.isnan(perf_array[i, j]):
                    text = ax.text(j, i, f'{perf_array[i, j]:.1f}',
                                 ha="center", va="center", color="black", fontsize=10)
        
        ax.set_title('Algorithm Performance Across Environments\n(Normalized by Environment)', 
                    fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel('Environment', fontsize=12)
        ax.set_ylabel('Algorithm', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Heatmap saved to: {save_path}")
        
        plt.show()
    
    def create_algorithm_ranking(self, save_path: str = None):
        """
        Create bar plot showing algorithm rankings across environments.
        
        Args:
            save_path: Path to save plot
        """
        print("\nCreating algorithm ranking plot...")
        
        # Compute rankings (1 = best, 4 = worst) for each environment
        rankings = {algo: [] for algo in self.algorithms}
        
        for env_name in self.environments.keys():
            env_scores = []
            for algo in self.algorithms:
                if env_name in self.data and algo in self.data[env_name]:
                    score = self.data[env_name][algo]['mean_final_reward']
                    env_scores.append((algo, score))
            
            # Sort by score (descending) and assign ranks
            env_scores.sort(key=lambda x: x[1], reverse=True)
            for rank, (algo, _) in enumerate(env_scores, start=1):
                rankings[algo].append(rank)
        
        # Compute average rank
        avg_ranks = {algo: np.mean(ranks) if ranks else 4 
                    for algo, ranks in rankings.items()}
        
        # Sort algorithms by average rank
        sorted_algos = sorted(avg_ranks.items(), key=lambda x: x[0])
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 6))
        
        algo_names = [self.algo_display_names[a] for a, _ in sorted_algos]
        avg_rank_values = [r for _, r in sorted_algos]
        colors_map = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        
        bars = ax.bar(algo_names, avg_rank_values, color=colors_map, 
                     alpha=0.7, edgecolor='black', linewidth=1.5)
        
        # Add value labels
        for bar, rank in zip(bars, avg_rank_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                   f'{rank:.2f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax.set_ylabel('Average Rank (lower is better)', fontsize=12)
        ax.set_xlabel('Algorithm', fontsize=12)
        ax.set_title('Algorithm Ranking Across All Environments', fontsize=14, fontweight='bold')
        ax.set_ylim([0, 4.5])
        ax.axhline(y=1, color='green', linestyle='--', linewidth=1, alpha=0.5, label='Best Rank')
        ax.axhline(y=4, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Worst Rank')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Ranking plot saved to: {save_path}")
        
        plt.show()
        
        # Print detailed rankings
        print("\n" + "="*80)
        print("DETAILED RANKINGS BY ENVIRONMENT")
        print("="*80)
        for env_name in self.environments.keys():
            print(f"\n{env_name}:")
            env_scores = []
            for algo in self.algorithms:
                if env_name in self.data and algo in self.data[env_name]:
                    score = self.data[env_name][algo]['mean_final_reward']
                    env_scores.append((self.algo_display_names[algo], score))
            env_scores.sort(key=lambda x: x[1], reverse=True)
            for rank, (algo, score) in enumerate(env_scores, start=1):
                print(f"  {rank}. {algo}: {score:.2f}")
    
    def create_variance_comparison(self, save_path: str = None):
        """
        Create plot comparing variance/stability across algorithms.
        
        Args:
            save_path: Path to save plot
        """
        print("\nCreating variance comparison plot...")
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for idx, env_name in enumerate(self.environments.keys()):
            ax = axes[idx]
            
            algo_names = []
            means = []
            stds = []
            colors = []
            color_map = {'REINFORCE': '#1f77b4', 'A2C_Separate': '#ff7f0e', 
                        'A2C_Shared': '#2ca02c', 'A2C_GAE': '#d62728'}
            
            for algo in self.algorithms:
                if env_name in self.data and algo in self.data[env_name]:
                    metrics = self.data[env_name][algo]
                    algo_names.append(self.algo_display_names[algo])
                    means.append(metrics['mean_final_reward'])
                    stds.append(metrics['std_final_reward'])
                    colors.append(color_map[algo])
            
            # Create scatter plot
            ax.scatter(means, stds, s=200, c=colors, alpha=0.6, edgecolors='black', linewidth=2)
            
            # Add labels
            for i, name in enumerate(algo_names):
                ax.annotate(name, (means[i], stds[i]), 
                          fontsize=9, ha='center', va='center', fontweight='bold')
            
            ax.set_xlabel('Mean Final Reward', fontsize=11)
            ax.set_ylabel('Standard Deviation', fontsize=11)
            ax.set_title(env_name.split('-')[0], fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
        
        fig.suptitle('Performance vs Stability Trade-off', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Variance comparison saved to: {save_path}")
        
        plt.show()
    
    def generate_report(self, output_dir: str = "results/analysis"):
        """
        Generate comprehensive analysis report with all plots and tables.
        
        Args:
            output_dir: Directory to save analysis outputs
        """
        os.makedirs(output_dir, exist_ok=True)
        
        print("="*80)
        print("GENERATING COMPREHENSIVE ANALYSIS REPORT")
        print("="*80 + "\n")
        
        # Load all data
        self.load_all_metrics()
        
        # Create summary table
        summary_path = os.path.join(output_dir, "summary_table.csv")
        df, pivot_mean, pivot_std = self.create_summary_table(save_path=summary_path)
        
        # Create performance heatmap
        heatmap_path = os.path.join(output_dir, "performance_heatmap.png")
        self.create_performance_heatmap(save_path=heatmap_path)
        
        # Create algorithm ranking
        ranking_path = os.path.join(output_dir, "algorithm_ranking.png")
        self.create_algorithm_ranking(save_path=ranking_path)
        
        # Create variance comparison
        variance_path = os.path.join(output_dir, "variance_comparison.png")
        self.create_variance_comparison(save_path=variance_path)
        
        # Generate markdown report
        self._generate_markdown_report(output_dir, df, pivot_mean, pivot_std)
        
        print("\n" + "="*80)
        print("ANALYSIS REPORT COMPLETE")
        print("="*80)
        print(f"\nAll outputs saved to: {output_dir}")
        print("\nGenerated files:")
        print("  - summary_table.csv (detailed)")
        print("  - summary_table_mean.csv (pivoted)")
        print("  - summary_table_std.csv (pivoted)")
        print("  - performance_heatmap.png")
        print("  - algorithm_ranking.png")
        print("  - variance_comparison.png")
        print("  - analysis_report.md")
    
    def _generate_markdown_report(self, output_dir: str, df: pd.DataFrame, 
                                  pivot_mean: pd.DataFrame, pivot_std: pd.DataFrame):
        """Generate markdown report summarizing findings."""
        report_path = os.path.join(output_dir, "analysis_report.md")
        
        with open(report_path, 'w') as f:
            f.write("# RL Homework Analysis Report\n\n")
            f.write("## Experiment Overview\n\n")
            f.write(f"- **Environments**: {', '.join(self.environments.keys())}\n")
            f.write(f"- **Algorithms**: {', '.join([self.algo_display_names[a] for a in self.algorithms])}\n")
            f.write(f"- **Seeds per experiment**: 5\n\n")
            
            f.write("## Mean Final Rewards by Environment\n\n")
            f.write(pivot_mean.to_markdown())
            f.write("\n\n")
            
            f.write("## Standard Deviations\n\n")
            f.write(pivot_std.to_markdown())
            f.write("\n\n")
            
            f.write("## Key Findings\n\n")
            
            # Find best algorithm per environment
            for env_name in self.environments.keys():
                best_algo = None
                best_score = -float('inf')
                for algo in self.algorithms:
                    if env_name in self.data and algo in self.data[env_name]:
                        score = self.data[env_name][algo]['mean_final_reward']
                        if score > best_score:
                            best_score = score
                            best_algo = self.algo_display_names[algo]
                
                f.write(f"- **{env_name}**: Best algorithm is {best_algo} with {best_score:.2f} reward\n")
            
            f.write("\n## Visualizations\n\n")
            f.write("See generated PNG files for detailed comparisons.\n")
        
        print(f"\nMarkdown report saved to: {report_path}")


def main():
    """Main analysis function."""
    analyzer = ExperimentAnalyzer(results_base_dir="results")
    analyzer.generate_report(output_dir="results/analysis")


if __name__ == "__main__":
    main()
