"""
Reward Structure Sensitivity Experiment

Tests how reward sparsity/richness affects strategy performance.
"""

import numpy as np
import pickle
import time
import matplotlib.pyplot as plt
from experiment import run_experiments
from visualize import plot_results_combined


def plot_reward_sensitivity_results(results_dict, save_path=None):
    reward_configs = {}
    for key in results_dict.keys():
        parts = key.split('_')
        reward_type = parts[0]
        b = parts[1]
        
        if reward_type not in reward_configs:
            reward_configs[reward_type] = {}
        reward_configs[reward_type][b] = results_dict[key]
    
    fig, axes = plt.subplots(len(reward_configs), 2, figsize=(14, 5*len(reward_configs)))
    
    if len(reward_configs) == 1:
        axes = axes.reshape(1, -1)
    
    reward_labels = {
        'sparse': 'Sparse Rewards (σ=0.1)',
        'rich': 'Rich Rewards (σ=5.0)',
        'biased': 'Biased Rewards (μ=2.0, σ=1.0)'
    }
    
    for row_idx, (reward_type, branches) in enumerate(reward_configs.items()):
        label = reward_labels.get(reward_type, reward_type)
        
        ax1 = axes[row_idx, 0]
        if 'b1' in branches:
            res = branches['b1']
            ax1.plot(res['eval_points'], res['uniform'], 
                    'g-', linewidth=2, label='Uniform', alpha=0.8)
            ax1.plot(res['eval_points'], res['on_policy'], 
                    'g--', linewidth=2, label='On-Policy', alpha=0.8)
        ax1.set_xlabel('Computation time, in expected updates', fontsize=11)
        ax1.set_ylabel('Value of start state', fontsize=11)
        ax1.set_title(f'{label} - b=1', fontsize=12, fontweight='bold')
        ax1.legend(loc='best', fontsize=10)
        ax1.grid(True, alpha=0.3)

        ax2 = axes[row_idx, 1]
        if 'b3' in branches:
            res = branches['b3']
            ax2.plot(res['eval_points'], res['uniform'], 
                    'r-', linewidth=2, label='Uniform', alpha=0.8)
            ax2.plot(res['eval_points'], res['on_policy'], 
                    'r--', linewidth=2, label='On-Policy', alpha=0.8)
        ax2.set_xlabel('Computation time, in expected updates', fontsize=11)
        ax2.set_ylabel('Value of start state', fontsize=11)
        ax2.set_title(f'{label} - b=3', fontsize=12, fontweight='bold')
        ax2.legend(loc='best', fontsize=10)
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()


def plot_comparison_summary(results_dict, save_path=None):
    """
    Create a summary plot comparing final values across reward structures.
    """
    reward_configs = {
        'sparse': {'mean': 0.0, 'std': 0.1, 'label': 'Sparse (σ=0.1)'},
        'standard': {'mean': 0.0, 'std': 1.0, 'label': 'Standard (σ=1.0)'},
        'rich': {'mean': 0.0, 'std': 5.0, 'label': 'Rich (σ=5.0)'},
        'biased': {'mean': 2.0, 'std': 1.0, 'label': 'Biased (μ=2.0)'}
    }
    
    comparison_data = {}
    for reward_type, _ in reward_configs.items():
        comparison_data[reward_type] = {'b1': {}, 'b3': {}}
        
        for b in ['b1', 'b3']:
            key = f'{reward_type}_{b}'
            if key in results_dict:
                res = results_dict[key]
                comparison_data[reward_type][b] = {
                    'uniform': res['uniform'][-1],
                    'on_policy': res['on_policy'][-1]
                }
    
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    reward_types = list(comparison_data.keys())
    x = np.arange(len(reward_types))
    width = 0.35
    
    uniform_b1 = [comparison_data[rt]['b1'].get('uniform', 0) for rt in reward_types]
    on_policy_b1 = [comparison_data[rt]['b1'].get('on_policy', 0) for rt in reward_types]
    
    ax1.bar(x - width/2, uniform_b1, width, label='Uniform', alpha=0.8)
    ax1.bar(x + width/2, on_policy_b1, width, label='On-Policy', alpha=0.8)
    ax1.set_xlabel('Reward Structure', fontsize=12)
    ax1.set_ylabel('Final Value (100 updates)', fontsize=12)
    ax1.set_title('Branching Factor b=1', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([reward_configs[rt]['label'] for rt in reward_types], rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    uniform_b3 = [comparison_data[rt]['b3'].get('uniform', 0) for rt in reward_types]
    on_policy_b3 = [comparison_data[rt]['b3'].get('on_policy', 0) for rt in reward_types]
    
    ax2.bar(x - width/2, uniform_b3, width, label='Uniform', alpha=0.8)
    ax2.bar(x + width/2, on_policy_b3, width, label='On-Policy', alpha=0.8)
    ax2.set_xlabel('Reward Structure', fontsize=12)
    ax2.set_ylabel('Final Value (100 updates)', fontsize=12)
    ax2.set_title('Branching Factor b=3', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels([reward_configs[rt]['label'] for rt in reward_types], rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Summary figure saved to {save_path}")
    
    plt.show()


def main():
    num_states = 5000
    branching_factors = [1, 3]
    max_backups = 50
    num_tasks = 10
    
    reward_configs = [
        {'name': 'sparse', 'mean': 0.0, 'std': 0.1, 'label': 'Sparse (σ=0.1)'},
        {'name': 'standard', 'mean': 0.0, 'std': 1.0, 'label': 'Standard (σ=1.0)'},
        {'name': 'rich', 'mean': 0.0, 'std': 5.0, 'label': 'Rich (σ=5.0)'},
        {'name': 'biased', 'mean': 2.0, 'std': 1.0, 'label': 'Biased (μ=2.0, σ=1.0)'}
    ]
    
    overall_start_time = time.time()
    
    print("=" * 60)
    print("Reward Structure Sensitivity Experiment")
    print("=" * 60)
    print(f"Parameters:")
    print(f"  States: {num_states:,}")
    print(f"  Branching factors: {branching_factors}")
    print(f"  Max backups: {max_backups:,}")
    print(f"  Number of tasks: {num_tasks}")
    print(f"  Reward configurations: {len(reward_configs)}")
    print(f"=" * 60)
    
    results = {}
    
    total_experiments = len(reward_configs) * len(branching_factors)
    exp_count = 0
    
    for reward_config in reward_configs:
        reward_name = reward_config['name']
        reward_mean = reward_config['mean']
        reward_std = reward_config['std']
        
        print(f"\n{'='*60}")
        print(f"Reward Structure: {reward_config['label']}")
        print(f"{'='*60}")
        
        for b in branching_factors:
            exp_count += 1
            branch_start_time = time.time()
            
            print(f"\n  Branching Factor b={b} ({exp_count}/{total_experiments})")
            print(f"  Reward: μ={reward_mean}, σ={reward_std}")
            
            experiment_results = run_experiments(
                num_states=num_states,
                branching_factor=b,
                max_backups=max_backups,
                num_tasks=num_tasks,
                verbose=False,
                reward_mean=reward_mean,
                reward_std=reward_std
            )
            
            key = f'{reward_name}_b{b}'
            results[key] = experiment_results
            
            branch_time = time.time() - branch_start_time
            
            print(f"  Completed in {branch_time/60:.2f} minutes")
            print(f"    Final uniform value: {experiment_results['uniform'][-1]:.4f}")
            print(f"    Final on-policy value: {experiment_results['on_policy'][-1]:.4f}")
            
            if exp_count < total_experiments:
                elapsed = time.time() - overall_start_time
                avg_time = elapsed / exp_count
                remaining = avg_time * (total_experiments - exp_count)
                print(f"    Est. remaining: {remaining/60:.2f} minutes")
    
    total_time = time.time() - overall_start_time
    
    results_file = 'reward_sensitivity_results.pkl'
    print(f"\n{'='*60}")
    print(f"Saving results to {results_file}...", end=' ', flush=True)
    with open(results_file, 'wb') as f:
        pickle.dump(results, f)
    print("Done")
    
    print("\nGenerating plots...")
    
    plot_reward_sensitivity_results(results, save_path='reward_sensitivity_detailed.png')
    
    plot_comparison_summary(results, save_path='reward_sensitivity_summary.png')
    
    print(f"\n{'='*60}")
    print(f"Total experiment time: {total_time/60:.2f} minutes ({total_time/3600:.2f} hours)")
    print(f"{'='*60}")
    
    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS")
    print("=" * 60)
    
    for reward_config in reward_configs:
        reward_name = reward_config['name']
        print(f"\n{reward_config['label']}:")
        
        for b in branching_factors:
            key = f'{reward_name}_b{b}'
            if key in results:
                res = results[key]
                uniform_final = res['uniform'][-1]
                on_policy_final = res['on_policy'][-1]
                diff = uniform_final - on_policy_final
                
                print(f"  b={b}:")
                print(f"    Uniform: {uniform_final:.4f}")
                print(f"    On-Policy: {on_policy_final:.4f}")
                print(f"    Difference: {diff:.4f} ({'Uniform' if diff > 0 else 'On-Policy'} leads)")


if __name__ == '__main__':
    main()

