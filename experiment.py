import numpy as np
import time
from typing import Dict, List
from task_generator import generate_task
from q_learning import QLearning
from update_strategies import UniformUpdateStrategy, OnPolicyUpdateStrategy


def run_single_experiment(num_states: int, branching_factor: int, 
                         max_backups: int, eval_points: List[int],
                         seed: int = None, verbose: bool = False,
                         reward_mean: float = 0.0, reward_std: float = 1.0) -> Dict[str, List[float]]:
    task_start_time = time.time()
    
    if verbose:
        print(f"    Generating task...", end=' ', flush=True)
    task = generate_task(num_states, branching_factor, seed=seed,
                        reward_mean=reward_mean, reward_std=reward_std)
    if verbose:
        print("Done")
    
    q_uniform = QLearning(task)
    q_on_policy = QLearning(task)
    
    uniform_strategy = UniformUpdateStrategy(task, q_uniform)
    on_policy_strategy = OnPolicyUpdateStrategy(task, q_on_policy, epsilon=0.1)
    
    uniform_values = []
    on_policy_values = []
    
    eval_idx = 0
    current_backup = 0
    
    last_progress_log = 0
    progress_interval = max(1, max_backups // 20)
    
    if eval_points and eval_points[0] == 0:
        if verbose:
            print(f"    Evaluating at backup 0...", end=' ', flush=True)
        uniform_val = q_uniform.get_max_q_value(0)
        on_policy_val = q_on_policy.get_max_q_value(0)
        uniform_values.append(uniform_val)
        on_policy_values.append(on_policy_val)
        eval_idx = 1
        if verbose:
            print(f"Uniform={uniform_val:.4f}, On-policy={on_policy_val:.4f}")
    
    while current_backup < max_backups and eval_idx < len(eval_points):
        uniform_strategy.perform_full_backup()
        on_policy_strategy.perform_full_backup()
        current_backup += 1
        
        if verbose and (current_backup - last_progress_log >= progress_interval or 
                       current_backup == max_backups):
            progress_pct = (current_backup / max_backups) * 100
            elapsed = time.time() - task_start_time
            rate = current_backup / elapsed if elapsed > 0 else 0
            remaining = (max_backups - current_backup) / rate if rate > 0 else 0
            
            print(f"    Backup {current_backup}/{max_backups} ({progress_pct:.1f}%) | "
                  f"Elapsed: {elapsed:.1f}s | "
                  f"Est. remaining: {remaining:.1f}s", flush=True)
            last_progress_log = current_backup
        
        while eval_idx < len(eval_points) and current_backup >= eval_points[eval_idx]:
            if verbose:
                print(f"    Evaluating at backup {current_backup}...", end=' ', flush=True)
            uniform_val = q_uniform.get_max_q_value(0)
            on_policy_val = q_on_policy.get_max_q_value(0)
            
            uniform_values.append(uniform_val)
            on_policy_values.append(on_policy_val)
            
            if verbose:
                print(f"Uniform={uniform_val:.4f}, On-policy={on_policy_val:.4f}")
            
            eval_idx += 1
    
    while eval_idx < len(eval_points):
        if verbose:
            print(f"    Final evaluation at backup {max_backups}...", end=' ', flush=True)
        uniform_val = q_uniform.get_max_q_value(0)
        on_policy_val = q_on_policy.get_max_q_value(0)
        
        uniform_values.append(uniform_val)
        on_policy_values.append(on_policy_val)
        
        if verbose:
            print(f"Uniform={uniform_val:.4f}, On-policy={on_policy_val:.4f}")
        
        eval_idx += 1
    
    task_time = time.time() - task_start_time
    if verbose:
        print(f"    Task completed in {task_time:.2f}s")
    
    return {
        'uniform': uniform_values,
        'on_policy': on_policy_values
    }


def run_experiments(num_states: int, branching_factor: int, 
                   max_backups: int, num_tasks: int = 200,
                   eval_points: List[int] = None, verbose: bool = True,
                   reward_mean: float = 0.0, reward_std: float = 1.0) -> Dict[str, np.ndarray]:
    experiment_start_time = time.time()
    
    if eval_points is None:
        eval_points = generate_log_eval_points(max_backups)
    
    all_uniform = []
    all_on_policy = []
    
    print(f"\nRunning experiments: {num_tasks} tasks, b={branching_factor}, {num_states} states")
    print(f"Reward distribution: μ={reward_mean}, σ={reward_std}")
    print(f"Max backups: {max_backups:,}, Evaluation points: {len(eval_points)}")
    print(f"{'='*60}")
    
    task_times = []
    
    for task_idx in range(num_tasks):
        task_iter_start = time.time()
        
        task_verbose = verbose and (task_idx < 3 or (task_idx + 1) % 10 == 0)
        
        if task_verbose:
            print(f"\n  Task {task_idx + 1}/{num_tasks} (seed={task_idx})")
        elif (task_idx + 1) % 10 == 0:
            elapsed = time.time() - experiment_start_time
            avg_task_time = np.mean(task_times) if task_times else 0
            remaining_tasks = num_tasks - (task_idx + 1)
            est_remaining = avg_task_time * remaining_tasks if avg_task_time > 0 else 0
            
            print(f"  Task {task_idx + 1}/{num_tasks} | "
                  f"Elapsed: {elapsed/60:.1f}min | "
                  f"Avg per task: {avg_task_time:.1f}s | "
                  f"Est. remaining: {est_remaining/60:.1f}min")
        
        results = run_single_experiment(
            num_states=num_states,
            branching_factor=branching_factor,
            max_backups=max_backups,
            eval_points=eval_points,
            seed=task_idx,
            verbose=task_verbose,
            reward_mean=reward_mean,
            reward_std=reward_std
        )
        
        all_uniform.append(results['uniform'])
        all_on_policy.append(results['on_policy'])
        
        task_time = time.time() - task_iter_start
        task_times.append(task_time)
        
        if not task_verbose and (task_idx + 1) % 10 != 0:
            print(".", end='', flush=True)
            if (task_idx + 1) % 50 == 0:
                print()
    
    print()
    
    uniform_mean = np.mean(all_uniform, axis=0)
    on_policy_mean = np.mean(all_on_policy, axis=0)
    
    total_time = time.time() - experiment_start_time
    avg_task_time = np.mean(task_times)
    
    print(f"\n{'='*60}")
    print(f"Completed {num_tasks} tasks in {total_time/60:.2f} minutes")
    print(f"Average time per task: {avg_task_time:.2f}s")
    print(f"Final uniform value: {uniform_mean[-1]:.4f}")
    print(f"Final on-policy value: {on_policy_mean[-1]:.4f}")
    print(f"{'='*60}")
    
    return {
        'uniform': uniform_mean,
        'on_policy': on_policy_mean,
        'eval_points': np.array(eval_points)
    }

def generate_log_eval_points(max_backups: int, num_points: int = 100) -> List[int]:
    log_points = np.logspace(0, np.log10(max_backups), num_points)
    
    eval_points = sorted(set(int(p) for p in log_points))
    
    eval_points = [0] + eval_points + [max_backups]
    eval_points = sorted(set(eval_points))
    
    return eval_points

