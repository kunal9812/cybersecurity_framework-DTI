"""
visualize.py
------------
Generates all charts and plots for the framework demo.
Saves them to the results/ folder.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os

# Clean plot style
plt.style.use('seaborn-v0_8-darkgrid')
COLORS = ['#2196F3', '#F44336', '#4CAF50', '#FF9800', '#9C27B0']


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def plot_attack_success_rates(attack_results: dict, defense_results: list,
                               save_path="results/asr_comparison.png"):
    """Bar chart: ASR before vs after defense for each attack type."""
    ensure_dir(os.path.dirname(save_path))
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    attacks = [r['attack'] for r in defense_results]
    asr_before = [r['asr_undefended'] * 100 for r in defense_results]
    asr_after  = [r['asr_defended']   * 100 for r in defense_results]
    
    x = np.arange(len(attacks))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, asr_before, width, label='Without Defense',
                   color='#F44336', alpha=0.85, edgecolor='white')
    bars2 = ax.bar(x + width/2, asr_after,  width, label='With Defense',
                   color='#4CAF50', alpha=0.85, edgecolor='white')
    
    # Add value labels on bars
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9)
    
    ax.set_xlabel('Attack Type', fontsize=12)
    ax.set_ylabel('Attack Success Rate (%)', fontsize=12)
    ax.set_title('Attack Success Rate: Before vs After Defense\n'
                 '(Lower is better)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(attacks, rotation=15, ha='right')
    ax.legend(fontsize=11)
    ax.set_ylim(0, 105)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  💾 Saved: {save_path}")


def plot_trust_distribution(trust_scores_clean, trust_scores_adv,
                             save_path="results/trust_distribution.png"):
    """Histogram: trust score distribution for clean vs adversarial inputs."""
    ensure_dir(os.path.dirname(save_path))
    
    fig, ax = plt.subplots(figsize=(9, 5))
    
    ax.hist(trust_scores_clean, bins=30, alpha=0.65, color='#2196F3',
            label='Clean Inputs', density=True, edgecolor='white')
    ax.hist(trust_scores_adv,   bins=30, alpha=0.65, color='#F44336',
            label='Adversarial Inputs', density=True, edgecolor='white')
    
    # Draw threshold lines
    ax.axvline(x=0.3, color='#F44336', linestyle='--', linewidth=2,
               label='Block threshold (0.3)')
    ax.axvline(x=0.6, color='#FF9800', linestyle='--', linewidth=2,
               label='Review threshold (0.6)')
    
    # Shade zones
    ax.axvspan(0, 0.3,   alpha=0.08, color='red',    label='_Block zone')
    ax.axvspan(0.3, 0.6, alpha=0.08, color='orange', label='_Review zone')
    ax.axvspan(0.6, 1.0, alpha=0.08, color='green',  label='_Allow zone')
    
    ax.set_xlabel('Trust Score', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Trust Score Distribution: Clean vs Adversarial',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.set_xlim(0, 1)
    
    # Zone labels
    ax.text(0.15, ax.get_ylim()[1]*0.9, 'BLOCK',  ha='center', color='red',    fontweight='bold', fontsize=9)
    ax.text(0.45, ax.get_ylim()[1]*0.9, 'REVIEW', ha='center', color='orange', fontweight='bold', fontsize=9)
    ax.text(0.8,  ax.get_ylim()[1]*0.9, 'ALLOW',  ha='center', color='green',  fontweight='bold', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  💾 Saved: {save_path}")


def plot_adaptive_vs_static(adaptive_results: dict,
                             save_path="results/adaptive_vs_static.png"):
    """Line chart: adaptive vs static model accuracy over drifting data chunks."""
    ensure_dir(os.path.dirname(save_path))
    
    fig, ax = plt.subplots(figsize=(9, 5))
    
    chunks   = adaptive_results['chunks']
    static   = [v * 100 for v in adaptive_results['static_accuracies']]
    adaptive = [v * 100 for v in adaptive_results['adaptive_accuracies']]
    x = range(len(chunks))
    
    ax.plot(x, static,   'o-', color='#F44336', linewidth=2.5, markersize=8,
            label='Static Model (no adaptation)', zorder=3)
    ax.plot(x, adaptive, 's-', color='#4CAF50', linewidth=2.5, markersize=8,
            label='Adaptive Model (our framework)', zorder=3)
    
    # Fill between
    ax.fill_between(x, static, adaptive,
                    where=[a > s for a, s in zip(adaptive, static)],
                    alpha=0.15, color='#4CAF50', label='Improvement')
    
    ax.set_xlabel('Data Chunk (increasing drift →)', fontsize=12)
    ax.set_ylabel('Detection Accuracy (%)', fontsize=12)
    ax.set_title('Static vs Adaptive Model Under Concept Drift\n'
                 '(Higher is better)', fontsize=14, fontweight='bold')
    ax.set_xticks(list(x))
    ax.set_xticklabels(chunks, rotation=15)
    ax.legend(fontsize=11)
    ax.set_ylim(50, 102)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  💾 Saved: {save_path}")


def plot_metrics_comparison(baseline_metrics: dict, defended_metrics: dict,
                             save_path="results/metrics_comparison.png"):
    """Radar/bar chart comparing baseline vs defended model metrics."""
    ensure_dir(os.path.dirname(save_path))
    
    metric_names = ['Accuracy', 'F1 Score', 'Precision', 'Recall']
    metric_keys  = ['accuracy', 'f1', 'precision', 'recall']
    
    baseline_vals  = [baseline_metrics.get(k, 0) * 100 for k in metric_keys]
    defended_vals  = [defended_metrics.get(k, 0)  * 100 for k in metric_keys]
    
    fig, ax = plt.subplots(figsize=(9, 5))
    
    x     = np.arange(len(metric_names))
    width = 0.35
    
    ax.bar(x - width/2, baseline_vals, width, label='Baseline (no defense)',
           color='#F44336', alpha=0.85, edgecolor='white')
    ax.bar(x + width/2, defended_vals, width, label='With Trust-Aware Defense',
           color='#2196F3', alpha=0.85, edgecolor='white')
    
    for i, (b, d) in enumerate(zip(baseline_vals, defended_vals)):
        ax.text(i - width/2, b + 0.5, f'{b:.1f}%', ha='center', va='bottom', fontsize=9)
        ax.text(i + width/2, d + 0.5, f'{d:.1f}%', ha='center', va='bottom', fontsize=9)
    
    ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_title('Model Performance: Baseline vs Defended\n'
                 '(Under adversarial attack conditions)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 110)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  💾 Saved: {save_path}")


def plot_trust_components(trust_results_sample: list,
                           save_path="results/trust_components.png"):
    """Scatter plot showing how trust components vary across samples."""
    ensure_dir(os.path.dirname(save_path))
    
    be = [r['behavioral']  for r in trust_results_sample]
    re = [r['reputation']  for r in trust_results_sample]
    ie = [r['integrity']   for r in trust_results_sample]
    ts = [r['trust_score'] for r in trust_results_sample]
    
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    
    components = [('Behavioral Trust', be), ('Reputation Trust', re), ('Integrity Trust', ie)]
    colors_map = ['#2196F3', '#4CAF50', '#FF9800']
    
    for idx, (title, vals) in enumerate(components):
        sc = axes[idx].scatter(vals, ts, c=ts, cmap='RdYlGn', 
                               alpha=0.5, s=20, vmin=0, vmax=1)
        axes[idx].set_xlabel(title, fontsize=11)
        axes[idx].set_ylabel('Final Trust Score' if idx == 0 else '', fontsize=11)
        axes[idx].set_title(title, fontsize=12)
        axes[idx].axhline(y=0.3, color='red',    linestyle='--', alpha=0.5, linewidth=1)
        axes[idx].axhline(y=0.6, color='orange', linestyle='--', alpha=0.5, linewidth=1)
        axes[idx].set_xlim(0, 1)
        axes[idx].set_ylim(0, 1)
    
    plt.colorbar(sc, ax=axes[2], label='Trust Score')
    plt.suptitle('Trust Score Components vs Final Score', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  💾 Saved: {save_path}")
