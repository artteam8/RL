import sys
import random
import numpy as np
import types
from gymnasium.utils import seeding

try:
    from graphviz import Digraph
    import graphviz
    has_graphviz = True
except ImportError:
    has_graphviz = False

from Frozen_Lake import *

def get_action_value(mdp, state_values, state, action, gamma):
    """
    Computes the Q-value (expected return) of taking an action in a given state.
    This replaces the matrix multiplication P @ v from your basic code.
    """
    q_val = 0.0
    for s_next, prob in mdp.get_next_states(state, action).items():
        reward = mdp.get_reward(state, action, s_next)
        q_val += prob * (reward + gamma * state_values[s_next])
    return q_val

def value_iteration(mdp, gamma=0.99, theta=1e-6):
    """
    Value Iteration algorithm to find the optimal state values.
    """
    state_values = {s: 0.0 for s in mdp.get_all_states()}
    
    print("Starting Value Iteration...")
    iteration = 0
    while True:
        delta = 0.0
        new_state_values = {}
        
        for s in mdp.get_all_states():
            if mdp.is_terminal(s):
                new_state_values[s] = 0.0
                continue
            
            q_values = [get_action_value(mdp, state_values, s, a, gamma) 
                        for a in mdp.get_possible_actions(s)]
            
            max_q = max(q_values) if q_values else 0.0
            new_state_values[s] = max_q
            
            delta = max(delta, abs(max_q - state_values[s]))
        
        state_values = new_state_values
        iteration += 1
        
        if delta < theta:
            print(f"Converged after {iteration} iterations.")
            break
            
    return state_values

def get_optimal_policy(mdp, state_values, gamma=0.99):
    """
    Extracts the optimal policy from the optimal state values.
    """
    policy = {}
    for s in mdp.get_all_states():
        if mdp.is_terminal(s):
            policy[s] = None
            continue
        
        q_values = [get_action_value(mdp, state_values, s, a, gamma) 
                    for a in mdp.get_possible_actions(s)]
        actions = mdp.get_possible_actions(s)
        
        best_action = actions[np.argmax(q_values)]
        policy[s] = best_action
        
    return policy

def evaluate_policy(env, policy, num_episodes=1000, gamma=0.99):
    """
    Simulates the policy multiple times to find its average (expected) reward.
    """
    total_rewards_undiscounted = 0
    total_rewards_discounted = 0
    
    for _ in range(num_episodes):
        state = env.reset()
        episode_reward_undiscounted = 0
        episode_reward_discounted = 0
        done = False
        m = 1
        
        while not done:
            action = policy.get(state)
            if action is None: 
                break
            
            state, reward, done, _ = env.step(action)
            episode_reward_undiscounted += reward
            episode_reward_discounted += m * reward
            m *= gamma
            
        total_rewards_undiscounted += episode_reward_undiscounted
        total_rewards_discounted += episode_reward_discounted
        
    return total_rewards_undiscounted/num_episodes, total_rewards_discounted/num_episodes


if __name__ == "__main__":
    env = FrozenLakeEnv(map_name="4x4", slip_chance=0.2)
    
    state_values = value_iteration(env, gamma=0.99)
    
    policy = get_optimal_policy(env, state_values, gamma=0.99)

    print("\nTesting (Text Visualization)")
    s = env.reset()
    env.render()
    
    total_reward = 0
    steps = 0
    done = False
    
    while not done and steps < 50:
        action = policy[s]
        if action is None:
            break
        s, reward, done, _ = env.step(action)
        env.render()
        total_reward += reward
        steps += 1
        
    print(f"Episode finished after {steps} steps.")
    print(f"Total Reward: {total_reward}")
    if total_reward > 0:
        print("Success! Agent reached the Goal.")
    else:
        print("Failed. Agent fell into a Hole.")

    avg_reward_undiscounted, avg_reward_discounted = evaluate_policy(env, policy, num_episodes=10000, gamma=0.99)
    print(f"\nAverage reward over 10,000 episodes: {avg_reward_undiscounted:.4f} (undiscounted)")
    print(f"Average reward over 10,000 episodes: {avg_reward_discounted:.4f} (discounted)")
    
    initial_state = env.reset()
    theoretical_value = state_values[initial_state]
    print(f"Theoretical expected reward (v(s_0)): {theoretical_value:.4f} (discounted)")

    if has_graphviz:
        
        try:
            graph = plot_graph_optimal_strategy_and_state_values(env, state_values, gamma=0.99)
            graph.render('frozen_lake_optimal_policy', view=True, format='png')
        except Exception as e:
            print(f"Could not generate graph. Error: {e}")
    else:
        print("\nGraphviz library not found. Skipping graph generation.")
        print("To install, run: pip install graphviz (and install Graphviz system software)")
