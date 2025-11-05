
import numpy as np
from task_generator import EpisodicTask
    
class QLearning:
    def __init__(self, task: EpisodicTask, initial_value: float = 0.0):
        self.task = task
        self.num_states = task.num_states
        self.num_actions = task.num_actions
        self.discount = task.discount
        
        self.Q = np.zeros((self.num_states, self.num_actions)) + initial_value
    
    def expected_update(self, state: int, action: int):
        transitions = self.task.get_transitions(state, action)
        terminal_prob = self.task.terminal_prob
        
        new_value = 0.0
        
        for next_state, expected_reward, prob in transitions:
            max_next_q = np.max(self.Q[next_state])
            value = expected_reward + (1 - terminal_prob) * self.discount * max_next_q
            
            new_value += prob * value
        
        self.Q[state, action] = new_value
    
    def get_q_value(self, state: int, action: int) -> float:
        return self.Q[state, action]
    
    def get_max_q_value(self, state: int) -> float:
        return np.max(self.Q[state])
    
    def get_greedy_action(self, state: int) -> int:
        return np.argmax(self.Q[state])
    
    def get_epsilon_greedy_action(self, state: int, epsilon: float) -> int:
        if np.random.random() < epsilon:
            return np.random.randint(self.num_actions)
        else:
            return self.get_greedy_action(state)

