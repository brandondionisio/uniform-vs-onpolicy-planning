import matplotlib.pyplot as plt
import numpy as np
from typing import Dict


def plot_results(results_b1: Dict[str, np.ndarray], results_b3: Dict[str, np.ndarray],
                 save_path: str = None):
    _, axes = plt.subplots(2, 1, figsize=(10, 8))
    
    ax1 = axes[0]
    ax1.plot(results_b1['eval_points'], results_b1['uniform'], 
             'g-', linewidth=2, label='Uniform', alpha=0.8)
    ax1.plot(results_b1['eval_points'], results_b1['on_policy'], 
             'g--', linewidth=2, label='On-Policy', alpha=0.8)
    ax1.set_xlabel('Computation time, in expected updates', fontsize=12)
    ax1.set_ylabel('Value of start state under greedy policy', fontsize=12)
    ax1.set_title('b=1', fontsize=14, fontweight='bold')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, results_b1['eval_points'][-1]])
    
    ax2 = axes[1]
    ax2.plot(results_b3['eval_points'], results_b3['uniform'], 
             'r-', linewidth=2, label='Uniform', alpha=0.8)
    ax2.plot(results_b3['eval_points'], results_b3['on_policy'], 
             'r--', linewidth=2, label='On-Policy', alpha=0.8)
    ax2.set_xlabel('Computation time, in expected updates', fontsize=12)
    ax2.set_ylabel('Value of start state under greedy policy', fontsize=12)
    ax2.set_title('b=3', fontsize=14, fontweight='bold')
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, results_b3['eval_points'][-1]])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()


def plot_results_combined(results_b1: Dict[str, np.ndarray], results_b3: Dict[str, np.ndarray],
                         save_path: str = None):
    _, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    ax1.plot(results_b1['eval_points'], results_b1['uniform'], 
             'g-', linewidth=2, label='Uniform (solid)', alpha=0.8)
    ax1.plot(results_b1['eval_points'], results_b1['on_policy'], 
             'g--', linewidth=2, label='On-Policy (dashed)', alpha=0.8)
    ax1.set_xlabel('Computation time, in expected updates', fontsize=11)
    ax1.set_ylabel('Value of start state under greedy policy', fontsize=11)
    ax1.set_title('10,000 STATES - b=1', fontsize=12, fontweight='bold')
    ax1.legend(loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(results_b3['eval_points'], results_b3['uniform'], 
             'r-', linewidth=2, label='Uniform (solid)', alpha=0.8)
    ax2.plot(results_b3['eval_points'], results_b3['on_policy'], 
             'r--', linewidth=2, label='On-Policy (dashed)', alpha=0.8)
    ax2.set_xlabel('Computation time, in expected updates', fontsize=11)
    ax2.set_ylabel('Value of start state under greedy policy', fontsize=11)
    ax2.set_title('10,000 STATES - b=3', fontsize=12, fontweight='bold')
    ax2.legend(loc='best', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()

