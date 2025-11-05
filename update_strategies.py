from typing import Iterator, Tuple
from q_learning import QLearning
from task_generator import EpisodicTask


class UniformUpdateStrategy:
    def __init__(self, task: EpisodicTask, q_agent: QLearning):
        self.task = task
        self.q_agent = q_agent
        self.num_states = task.num_states
        self.num_actions = task.num_actions
        self.total_pairs = self.num_states * self.num_actions
    
    def get_update_order(self) -> Iterator[Tuple[int, int]]:
        for s in range(self.num_states):
            for a in range(self.num_actions):
                yield (s, a)
    
    def perform_full_backup(self):
        for state, action in self.get_update_order():
            self.q_agent.expected_update(state, action)


class OnPolicyUpdateStrategy:
    def __init__(self, task: EpisodicTask, q_agent: QLearning, epsilon: float = 0.1):
        self.task = task
        self.q_agent = q_agent
        self.epsilon = epsilon
        self.num_states = task.num_states
        self.num_actions = task.num_actions
        self.updates_per_backup = self.num_states * self.num_actions
    
    def simulate_episode(self) -> list:
        trajectory = []
        state = self.task.start_state
        
        max_steps = 10000
        steps = 0
        
        while steps < max_steps:
            action = self.q_agent.get_epsilon_greedy_action(state, self.epsilon)
            trajectory.append((state, action))
            
            next_state, _, is_terminal = self.task.sample_transition(state, action)
            
            if is_terminal:
                break
            
            state = next_state
            steps += 1
        
        return trajectory
    
    def perform_full_backup(self):
        updates_done = 0
        target_updates = self.updates_per_backup
        
        while updates_done < target_updates:
            trajectory = self.simulate_episode()
            
            for state, action in trajectory:
                if updates_done >= target_updates:
                    break
                
                self.q_agent.expected_update(state, action)
                updates_done += 1

