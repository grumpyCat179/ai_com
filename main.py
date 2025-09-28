# main.py

import time
import torch
from environment import GridEnvironment
from agents import AgentA, AgentB
from vocabulary import tokens_to_words
import config

def main():
    """
    Main function to run the simulation loop.
    """
    print("--- Initializing Codex Vecta Simulation ---")
    
    # Initialize the environment and agents
    env = GridEnvironment()
    agent_a = AgentA()
    agent_b = AgentB()

    # Reset the environment to get the initial state
    current_state = env.reset()
    
    # Initialize the score tracking system
    # We pass this to Agent A so it's aware of the game's state
    scores = [0.0, 0.0] # [score_a, score_b]
    tick_count = 0

    print("--- Starting Simulation Loop (Press Ctrl+C to stop) ---")
    try:
        while True:
            tick_count += 1
            print(f"\n--- Tick {tick_count} ---")

            # 1. Agent A observes the state AND scores, then generates a message
            # NEW LINE
            token_sequence, _, _ = agent_a.act(current_state, scores)
            
            # Log the human-readable version of the message
            word_sequence = tokens_to_words(token_sequence)
            print(f"Oracle (A) says: {word_sequence}")

            # 2. Agent B receives the tokens and chooses an action
            # CORRECTED LINE
            action, _, _ = agent_b.act(token_sequence)
            action_meaning = env.actions.get(action, "Unknown")
            print(f"Vector (B) chose action: {action} (Move: {action_meaning})")

            # 3. The environment processes the action and returns the outcome
            new_state, reward, done = env.step(action)
            
            # 4. UPDATE THE SCORES - This is the "binding"
            scores[0] += reward
            scores[1] += reward

            # Update the state for the next tick
            current_state = new_state

            print(f"Vector (B) new position: {env.agent_b_pos}")
            print(f"Target position: {env.marked_cell_pos}")
            print(f"Reward this tick: {reward:.2f}")
            print(f"Total reward so far: {scores[0]:.2f}")

            # Pause for a moment to make the simulation observable
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n--- Simulation stopped by user ---")
        print(f"Total ticks: {tick_count}")
        print(f"Final total reward: {scores[0]:.2f}")

if __name__ == '__main__':
    main()