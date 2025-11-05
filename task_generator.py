import numpy as np
from typing import Tuple

class EpisodicTask:
    def __init__(self, num_states: int, num_actions: int, branching_factor: int, 
                 terminal_prob: float = 0.1, reward_mean: float = 0.0, 
                 reward_std: float = 1.0, discount: float = 1.0, seed: int = None):
        self.num_states = num_states
        self.num_actions = num_actions
        self.branching_factor = branching_factor
        self.terminal_prob = terminal_prob
        self.reward_mean = reward_mean
        self.reward_std = reward_std
        self.discount = discount
        self.start_state = 0
        
        if seed is not None:
            np.random.seed(seed)
        
        self.transitions = {}
        self.terminal_mask = {}
        
        self._generate_transitions()
    
    def _generate_transitions(self):
        for s in range(self.num_states):
            self.transitions[s] = {}
            self.terminal_mask[s] = {}
            
            for a in range(self.num_actions):
                next_states = np.random.choice(self.num_states, size=self.branching_factor, replace=True)
                
                rewards = np.random.normal(self.reward_mean, self.reward_std, size=self.branching_factor)
                
                prob = 1.0 / self.branching_factor
                
                transition_dict = {}
                
                for next_s, reward in zip(next_states, rewards):
                    if next_s not in transition_dict:
                        transition_dict[next_s] = {'prob': 0.0, 'reward_sum': 0.0, 'count': 0}
                    transition_dict[next_s]['prob'] += prob
                    transition_dict[next_s]['reward_sum'] += reward * prob
                    transition_dict[next_s]['count'] += 1
                
                transition_list = []
                terminal_dict = {}
                
                for next_s, data in transition_dict.items():
                    expected_reward = data['reward_sum'] / data['prob'] if data['prob'] > 0 else 0.0
                    transition_list.append((next_s, expected_reward, data['prob']))
                    
                    terminal_prob_overall = 1 - (1 - self.terminal_prob) ** data['count']
                    terminal_dict[next_s] = terminal_prob_overall > 0.5
                
                self.transitions[s][a] = transition_list
                self.terminal_mask[s][a] = terminal_dict
    
    def get_transitions(self, state: int, action: int) -> list:
        return self.transitions[state][action]
    
    def is_terminal(self, state: int, action: int, next_state: int) -> bool:
        return self.terminal_mask[state][action].get(next_state, False)
    
    def sample_transition(self, state: int, action: int) -> Tuple[int, float, bool]:
        transitions = self.transitions[state][action]
        
        probs = [t[2] for t in transitions]
        next_states = [t[0] for t in transitions]
        rewards = [t[1] for t in transitions]
        
        idx = np.random.choice(len(transitions), p=probs)
        next_state = next_states[idx]
        reward = rewards[idx]
        
        is_terminal = self.is_terminal(state, action, next_state)
        if not is_terminal:
            is_terminal = np.random.random() < self.terminal_prob
        
        return next_state, reward, is_terminal


def generate_task(num_states: int, branching_factor: int, seed: int = None,
                  reward_mean: float = 0.0, reward_std: float = 1.0) -> EpisodicTask:
    return EpisodicTask(
        num_states=num_states,
        num_actions=2,
        branching_factor=branching_factor,
        terminal_prob=0.1,
        reward_mean=reward_mean,
        reward_std=reward_std,
        discount=1.0,
        seed=seed
    )

