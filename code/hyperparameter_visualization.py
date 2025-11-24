import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import rcParams

# Set English font and style
rcParams['font.family'] = 'DejaVu Sans'
rcParams['font.size'] = 12
rcParams['axes.labelsize'] = 14
rcParams['axes.titlesize'] = 16
rcParams['xtick.labelsize'] = 12
rcParams['ytick.labelsize'] = 12
rcParams['legend.fontsize'] = 12
rcParams['figure.titlesize'] = 18

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Based on the training logs, extract the hyperparameter combinations and their results
# From the logs, we can see the following completed combinations:

hyperparameter_results = [
    # Combination 1: {'n_estimators': 200, 'learning_rate': 0.05, 'max_depth': 7, 'num_leaves': 127}
    {
        'n_estimators': 200,
        'learning_rate': 0.05,
        'max_depth': 7,
        'num_leaves': 127,
        'mean_auc': 0.6947,
        'std_auc': 0.0005,
        'combination_id': 1
    },
    # Combination 2: {'n_estimators': 200, 'learning_rate': 0.05, 'max_depth': 7, 'num_leaves': 255}
    {
        'n_estimators': 200,
        'learning_rate': 0.05,
        'max_depth': 7,
        'num_leaves': 255,
        'mean_auc': 0.6942,
        'std_auc': 0.0003,
        'combination_id': 2
    },
    # Combination 3: {'n_estimators': 200, 'learning_rate': 0.05, 'max_depth': 9, 'num_leaves': 127}
    {
        'n_estimators': 200,
        'learning_rate': 0.05,
        'max_depth': 9,
        'num_leaves': 127,
        'mean_auc': 0.7036,
        'std_auc': 0.0007,
        'combination_id': 3
    },
    # Combination 4: {'n_estimators': 200, 'learning_rate': 0.05, 'max_depth': 9, 'num_leaves': 255}
    {
        'n_estimators': 200,
        'learning_rate': 0.05,
        'max_depth': 9,
        'num_leaves': 255,
        'mean_auc': 0.7088,
        'std_auc': 0.0007,
        'combination_id': 4
    },
    # Combination 5: {'n_estimators': 200, 'learning_rate': 0.05, 'max_depth': 11, 'num_leaves': 127}
    {
        'n_estimators': 200,
        'learning_rate': 0.05,
        'max_depth': 11,
        'num_leaves': 127,
        'mean_auc': 0.7122,
        'std_auc': 0.0004,
        'combination_id': 5
    },
    # Combination 6: {'n_estimators': 200, 'learning_rate': 0.05, 'max_depth': 11, 'num_leaves': 255}
    {
        'n_estimators': 200,
        'learning_rate': 0.05,
        'max_depth': 11,
        'num_leaves': 255,
        'mean_auc': 0.7193,
        'std_auc': 0.0009,
        'combination_id': 6
    },
    # Combination 7: {'n_estimators': 200, 'learning_rate': 0.1, 'max_depth': 7, 'num_leaves': 127}
    {
        'n_estimators': 200,
        'learning_rate': 0.1,
        'max_depth': 7,
        'num_leaves': 127,
        'mean_auc': 0.7088,
        'std_auc': 0.0007,
        'combination_id': 7
    },
    # Combination 8: {'n_estimators': 200, 'learning_rate': 0.1, 'max_depth': 7, 'num_leaves': 255}
    {
        'n_estimators': 200,
        'learning_rate': 0.1,
        'max_depth': 7,
        'num_leaves': 255,
        'mean_auc': 0.7187,
        'std_auc': 0.0004,
        'combination_id': 8
    },
    # Combination 9: {'n_estimators': 200, 'learning_rate': 0.1, 'max_depth': 9, 'num_leaves': 127}
    {
        'n_estimators': 200,
        'learning_rate': 0.1,
        'max_depth': 9,
        'num_leaves': 127,
        'mean_auc': 0.7304,
        'std_auc': 0.0006,
        'combination_id': 9
    },
    # Combination 10: {'n_estimators': 200, 'learning_rate': 0.1, 'max_depth': 9, 'num_leaves': 255}
    {
        'n_estimators': 200,
        'learning_rate': 0.1,
        'max_depth': 9,
        'num_leaves': 255,
        'mean_auc': 0.7305,
        'std_auc': 0.0006,
        'combination_id': 10
    },
    # Combination 11: {'n_estimators': 200, 'learning_rate': 0.1, 'max_depth': 11, 'num_leaves': 127}
    {
        'n_estimators': 200,
        'learning_rate': 0.1,
        'max_depth': 11,
        'num_leaves': 127,
        'mean_auc': 0.7221,
        'std_auc': 0.0003,
        'combination_id': 11
    },
    # Combination 12: {'n_estimators': 200, 'learning_rate': 0.1, 'max_depth': 11, 'num_leaves': 255}
    {
        'n_estimators': 200,
        'learning_rate': 0.1,
        'max_depth': 11,
        'num_leaves': 255,
        'mean_auc': 0.7376,
        'std_auc': 0.0007,
        'combination_id': 12
    }
]

# Create DataFrame
df = pd.DataFrame(hyperparameter_results)

# Find the best combination
best_combination = df.loc[df['mean_auc'].idxmax()]

print("=" * 60)
print("LIGHTGBM HYPERPARAMETER OPTIMIZATION RESULTS")
print("=" * 60)
print(f"\nBest Hyperparameter Combination:")
print(f"  Combination ID: {best_combination['combination_id']}")
print(f"  n_estimators: {int(best_combination['n_estimators'])}")
print(f"  learning_rate: {best_combination['learning_rate']}")
print(f"  max_depth: {int(best_combination['max_depth'])}")
print(f"  num_leaves: {int(best_combination['num_leaves'])}")
print(f"  Mean AUC: {best_combination['mean_auc']:.4f} ± {best_combination['std_auc']:.4f}")

print(f"\nAll Results Summary:")
print(df[['combination_id', 'n_estimators', 'learning_rate', 'max_depth', 'num_leaves', 'mean_auc', 'std_auc']].round(4))

# Create comprehensive visualization
fig = plt.figure(figsize=(20, 15))

# 1. Overall Performance Comparison
ax1 = plt.subplot(3, 3, 1)
bars = ax1.bar(range(len(df)), df['mean_auc'], yerr=df['std_auc'], 
               capsize=5, alpha=0.7, color='skyblue', edgecolor='navy')
ax1.set_xlabel('Hyperparameter Combination')
ax1.set_ylabel('Mean AUC Score')
ax1.set_title('LightGBM Hyperparameter Performance Comparison')
ax1.set_xticks(range(len(df)))
ax1.set_xticklabels([f'C{c}' for c in df['combination_id']], rotation=45)
ax1.grid(True, alpha=0.3)
ax1.set_ylim(0.69, 0.75)

# Highlight best combination
best_idx = df['mean_auc'].idxmax()
bars[best_idx].set_color('gold')
bars[best_idx].set_edgecolor('orange')
bars[best_idx].set_linewidth(2)

# 2. Learning Rate Impact
ax2 = plt.subplot(3, 3, 2)
lr_performance = df.groupby('learning_rate')['mean_auc'].agg(['mean', 'std']).reset_index()
ax2.errorbar(lr_performance['learning_rate'], lr_performance['mean'], 
            yerr=lr_performance['std'], marker='o', markersize=8, 
            linewidth=2, capsize=5)
ax2.set_xlabel('Learning Rate')
ax2.set_ylabel('Mean AUC Score')
ax2.set_title('Learning Rate Impact on Performance')
ax2.grid(True, alpha=0.3)
ax2.set_xscale('log')

# 3. Max Depth Impact
ax3 = plt.subplot(3, 3, 3)
depth_performance = df.groupby('max_depth')['mean_auc'].agg(['mean', 'std']).reset_index()
ax3.errorbar(depth_performance['max_depth'], depth_performance['mean'], 
             yerr=depth_performance['std'], marker='s', markersize=8, 
             linewidth=2, capsize=5, color='green')
ax3.set_xlabel('Max Depth')
ax3.set_ylabel('Mean AUC Score')
ax3.set_title('Max Depth Impact on Performance')
ax3.grid(True, alpha=0.3)

# 4. Number of Leaves Impact
ax4 = plt.subplot(3, 3, 4)
leaves_performance = df.groupby('num_leaves')['mean_auc'].agg(['mean', 'std']).reset_index()
ax4.errorbar(leaves_performance['num_leaves'], leaves_performance['mean'], 
             yerr=leaves_performance['std'], marker='^', markersize=8, 
             linewidth=2, capsize=5, color='red')
ax4.set_xlabel('Number of Leaves')
ax4.set_ylabel('Mean AUC Score')
ax4.set_title('Number of Leaves Impact on Performance')
ax4.grid(True, alpha=0.3)

# 5. Heatmap of Performance by Learning Rate and Max Depth
ax5 = plt.subplot(3, 3, 5)
pivot_lr_depth = df.pivot_table(values='mean_auc', index='learning_rate', columns='max_depth', aggfunc='mean')
sns.heatmap(pivot_lr_depth, annot=True, fmt='.4f', cmap='RdYlBu_r', ax=ax5, 
            cbar_kws={'label': 'Mean AUC'})
ax5.set_title('Performance Heatmap: Learning Rate vs Max Depth')
ax5.set_xlabel('Max Depth')
ax5.set_ylabel('Learning Rate')

# 6. Heatmap of Performance by Learning Rate and Num Leaves
ax6 = plt.subplot(3, 3, 6)
pivot_lr_leaves = df.pivot_table(values='mean_auc', index='learning_rate', columns='num_leaves', aggfunc='mean')
sns.heatmap(pivot_lr_leaves, annot=True, fmt='.4f', cmap='RdYlBu_r', ax=ax6,
            cbar_kws={'label': 'Mean AUC'})
ax6.set_title('Performance Heatmap: Learning Rate vs Num Leaves')
ax6.set_xlabel('Number of Leaves')
ax6.set_ylabel('Learning Rate')

# 7. Performance Distribution
ax7 = plt.subplot(3, 3, 7)
ax7.hist(df['mean_auc'], bins=10, alpha=0.7, color='lightblue', edgecolor='black')
ax7.axvline(best_combination['mean_auc'], color='red', linestyle='--', linewidth=2, 
            label=f'Best: {best_combination["mean_auc"]:.4f}')
ax7.axvline(df['mean_auc'].mean(), color='green', linestyle='--', linewidth=2, 
            label=f'Mean: {df["mean_auc"].mean():.4f}')
ax7.set_xlabel('Mean AUC Score')
ax7.set_ylabel('Frequency')
ax7.set_title('Distribution of AUC Scores')
ax7.legend()
ax7.grid(True, alpha=0.3)

# 8. Stability Analysis (Standard Deviation)
ax8 = plt.subplot(3, 3, 8)
ax8.scatter(df['mean_auc'], df['std_auc'], s=100, alpha=0.7, c=df['combination_id'], cmap='viridis')
ax8.set_xlabel('Mean AUC Score')
ax8.set_ylabel('Standard Deviation')
ax8.set_title('Performance Stability Analysis')
ax8.grid(True, alpha=0.3)
cbar = plt.colorbar(ax8.collections[0], ax=ax8)
cbar.set_label('Combination ID')

# 9. Parameter Importance (based on correlation with performance)
ax9 = plt.subplot(3, 3, 9)
correlations = df[['n_estimators', 'learning_rate', 'max_depth', 'num_leaves', 'mean_auc']].corr()['mean_auc'].drop('mean_auc')
correlations.plot(kind='bar', ax=ax9, color=['skyblue', 'lightgreen', 'salmon', 'gold'])
ax9.set_ylabel('Correlation with AUC')
ax9.set_title('Parameter Importance (Correlation)')
ax9.set_xticklabels(['n_estimators', 'learning_rate', 'max_depth', 'num_leaves'], rotation=45)
ax9.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('D:/Tare_projects/5481project/KKBOX/results/visualizations/lightgbm_hyperparameter_analysis.png', 
            dpi=300, bbox_inches='tight')
plt.show()

# Create detailed parameter comparison chart
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Learning Rate vs Max Depth
ax1 = axes[0, 0]
for lr in df['learning_rate'].unique():
    subset = df[df['learning_rate'] == lr]
    ax1.plot(subset['max_depth'], subset['mean_auc'], 'o-', 
             label=f'LR={lr}', markersize=8, linewidth=2)
ax1.set_xlabel('Max Depth')
ax1.set_ylabel('Mean AUC Score')
ax1.set_title('Learning Rate vs Max Depth Interaction')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Learning Rate vs Num Leaves
ax2 = axes[0, 1]
for lr in df['learning_rate'].unique():
    subset = df[df['learning_rate'] == lr]
    ax2.plot(subset['num_leaves'], subset['mean_auc'], 's-', 
             label=f'LR={lr}', markersize=8, linewidth=2)
ax2.set_xlabel('Number of Leaves')
ax2.set_ylabel('Mean AUC Score')
ax2.set_title('Learning Rate vs Num Leaves Interaction')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Max Depth vs Num Leaves
ax3 = axes[1, 0]
for depth in df['max_depth'].unique():
    subset = df[df['max_depth'] == depth]
    ax3.plot(subset['num_leaves'], subset['mean_auc'], '^-', 
             label=f'Depth={depth}', markersize=8, linewidth=2)
ax3.set_xlabel('Number of Leaves')
ax3.set_ylabel('Mean AUC Score')
ax3.set_title('Max Depth vs Num Leaves Interaction')
ax3.legend()
ax3.grid(True, alpha=0.3)

# Performance improvement over combinations
ax4 = axes[1, 1]
improvement = df['mean_auc'] - df['mean_auc'].iloc[0]
ax4.bar(range(len(df)), improvement, alpha=0.7, color='coral')
ax4.set_xlabel('Hyperparameter Combination')
ax4.set_ylabel('AUC Improvement from Baseline')
ax4.set_title('Performance Improvement Over Combinations')
ax4.set_xticks(range(len(df)))
ax4.set_xticklabels([f'C{c}' for c in df['combination_id']], rotation=45)
ax4.grid(True, alpha=0.3)
ax4.axhline(y=0, color='black', linestyle='-', linewidth=1)

plt.tight_layout()
plt.savefig('D:/Tare_projects/5481project/KKBOX/results/visualizations/lightgbm_parameter_interactions.png', 
            dpi=300, bbox_inches='tight')
plt.show()

print(f"\n" + "=" * 60)
print("VISUALIZATION FILES GENERATED:")
print("=" * 60)
print("1. lightgbm_hyperparameter_analysis.png - Comprehensive analysis")
print("2. lightgbm_parameter_interactions.png - Parameter interactions")
print("\nFiles saved to: D:/Tare_projects/5481project/KKBOX/results/visualizations/")
print("=" * 60)