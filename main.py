import pickle
import time
from experiment import run_experiments
from visualize import plot_results_combined


def main():
    num_states = 10000
    branching_factors = [1, 3]
    max_backups = 100
    num_tasks = 10
    
    overall_start_time = time.time()
    
    print("=" * 60)
    print("Reinforcement Learning Planning Comparison")
    print("Replicating Figure 8.8 (lower graph)")
    print("=" * 60)
    print(f"Parameters:")
    print(f"  States: {num_states:,}")
    print(f"  Branching factors: {branching_factors}")
    print(f"  Max backups: {max_backups:,}")
    print(f"  Number of tasks: {num_tasks}")
    print(f"=" * 60)
    
    print(f"\nEstimated runtime: 30-180 minutes (depending on CPU)")
    print(f"Progress will be logged throughout...")
    print()
    
    results = {}
    
    for b_idx, b in enumerate(branching_factors):
        branch_start_time = time.time()
        
        print(f"\n{'='*60}")
        print(f"Branching Factor b={b} ({b_idx + 1}/{len(branching_factors)})")
        print(f"{'='*60}")
        
        experiment_results = run_experiments(
            num_states=num_states,
            branching_factor=b,
            max_backups=max_backups,
            num_tasks=num_tasks,
            verbose=True
        )
        
        results[f'b_{b}'] = experiment_results
        
        branch_time = time.time() - branch_start_time
        
        print(f"\n{'='*60}")
        print(f"Completed experiments for b={b} in {branch_time/60:.2f} minutes")
        print(f"  Final uniform value: {experiment_results['uniform'][-1]:.4f}")
        print(f"  Final on-policy value: {experiment_results['on_policy'][-1]:.4f}")
        
        if b_idx < len(branching_factors) - 1:
            remaining_branches = len(branching_factors) - (b_idx + 1)
            estimated_remaining = branch_time * remaining_branches
            print(f"  Estimated time remaining: {estimated_remaining/60:.2f} minutes")
        print(f"{'='*60}")
    
    total_time = time.time() - overall_start_time
    
    results_file = 'experiment_results.pkl'
    print(f"\nSaving results to {results_file}...", end=' ', flush=True)
    with open(results_file, 'wb') as f:
        pickle.dump(results, f)
    print("Done")
    
    print("\nGenerating plots...", end=' ', flush=True)
    plot_results_combined(
        results['b_1'],
        results['b_3'],
        save_path='figure_8_8_replication.png'
    )
    print("Done")
    
    print(f"\n{'='*60}")
    print(f"Total experiment time: {total_time/60:.2f} minutes ({total_time/3600:.2f} hours)")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()

