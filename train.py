# train.py
# The main script for training the agents, now with interactive visualizer controls.

import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
import os
from collections import deque
import pygame

import config
from environment import GridEnvironment
from agents import AgentA, AgentB
from logger import DataLogger
from visualizer import Visualizer

def train():
    """
    Main training function orchestrating the simulation, data collection,
    and learning process for both agents.
    """
    print(f"Starting training on device: {config.DEVICE}")
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    
    logger = DataLogger(config.LOG_DIR) if config.LOGGING_ENABLED else None
    visualizer = Visualizer(config.GRID_SIZE) if config.VISUALIZATION_ENABLED else None

    env = GridEnvironment(grid_size=config.GRID_SIZE)
    agent_a = AgentA()
    agent_b = AgentB()

    if config.LOAD_MODELS:
        try:
            if config.ORACLE_MODEL_PATH and os.path.exists(config.ORACLE_MODEL_PATH):
                agent_a.model.load_state_dict(torch.load(config.ORACLE_MODEL_PATH, map_location=config.DEVICE))
                print(f"Loaded Oracle model from: {config.ORACLE_MODEL_PATH}")
            if config.VECTOR_MODEL_PATH and os.path.exists(config.VECTOR_MODEL_PATH):
                agent_b.model.load_state_dict(torch.load(config.VECTOR_MODEL_PATH, map_location=config.DEVICE))
                print(f"Loaded Vector model from: {config.VECTOR_MODEL_PATH}")
        except Exception as e:
            print(f"Error loading models: {e}. Starting from scratch.")

    optimizer_a = optim.Adam(agent_a.model.parameters(), lr=config.LEARNING_RATE)
    optimizer_b = optim.Adam(agent_b.model.parameters(), lr=config.LEARNING_RATE)
    scheduler_a = ReduceLROnPlateau(optimizer_a, **config.SCHEDULER_SETTINGS)
    scheduler_b = ReduceLROnPlateau(optimizer_b, **config.SCHEDULER_SETTINGS)

    update_step = 0
    total_optimizations = 0
    running = True
    recent_rewards = deque(maxlen=config.SCHEDULER_SETTINGS.get('patience', 50) + 10)
    
    current_state = env.reset()
    scores = [0.0, 0.0]
    
    # A simple object to hold the last known data for rendering when paused
    vision_data = type('VisionData', (), {})()
    vision_data.last_data = ([], torch.tensor(0.0), torch.tensor(0.0), None, None)

    print("\n--- Starting Continuous Simulation ---")
    while running:
        # --- PHASE 1: DATA COLLECTION (ROLLOUT) ---
        log_probs_a, values_a, entropies_a, log_probs_b, values_b, entropies_b, rewards = [], [], [], [], [], [], []
        rollout_reward = 0.0

        for t in range(config.ROLLOUT_STEPS):
            if visualizer:
                vis_status = 'running'
                while vis_status == 'paused':
                    tokens, _, value_a, _, policy_b = vision_data.last_data
                    value_b_item = values_b[-1].item() if values_b else 0.0
                    
                    vis_status = visualizer.draw(current_state, update_step, t, scores[0], total_optimizations, tokens, policy_b, (value_a.item(), value_b_item))
                    if vis_status == 'quit':
                        running = False
                        break
                if not running: break
            
            tokens, log_prob_a, value_a, entropy_a = agent_a.act(current_state, scores)
            action, log_prob_b, value_b, entropy_b, policy_b = agent_b.act(tokens)
            
            # Store last data for paused rendering
            vision_data.last_data = (tokens, log_prob_a, value_a, entropy_a, policy_b)

            next_state, reward, done = env.step(action)
            
            if visualizer:
                vis_status = visualizer.draw(current_state, update_step, t, scores[0], total_optimizations, tokens, policy_b, (value_a.item(), value_b.item()))
                if vis_status == 'quit': running = False
            
            if logger:
                logger.log_tick(update_step, t, config.GRID_SIZE, tokens, action, env.agent_b_pos,
                                env.marked_cell_pos, reward, scores[0], value_a, value_b)
            
            log_probs_a.append(log_prob_a); values_a.append(value_a); entropies_a.append(entropy_a)
            log_probs_b.append(log_prob_b); values_b.append(value_b); entropies_b.append(entropy_b)
            rewards.append(torch.tensor([reward], dtype=torch.float32, device=config.DEVICE))
            
            current_state = next_state
            scores[0] += reward; scores[1] += reward
            rollout_reward += reward
        
        if not running: break

        # --- PHASE 2: LEARNING (INDEPENDENT PPO UPDATE) ---
        total_optimizations += 1
        with torch.no_grad():
            _, _, last_value, _ = agent_a.act(current_state, scores)
        
        # Agent A's Calculation
        advantages_a = []; gae_a = 0
        for t in reversed(range(len(rewards))):
            next_val = values_a[t+1].squeeze() if t < len(rewards) - 1 else last_value
            delta = rewards[t] + config.GAMMA * next_val - values_a[t].squeeze()
            gae_a = delta + config.GAMMA * config.GAE_LAMBDA * gae_a
            advantages_a.insert(0, gae_a)
        advantages_a = torch.stack(advantages_a).squeeze()
        returns_a = advantages_a + torch.stack(values_a).squeeze()
        
        # Agent B's Calculation
        advantages_b = []; gae_b = 0
        for t in reversed(range(len(rewards))):
            next_val = values_b[t+1].squeeze() if t < len(rewards) - 1 else 0 
            delta = rewards[t] + config.GAMMA * next_val - values_b[t].squeeze()
            gae_b = delta + config.GAMMA * config.GAE_LAMBDA * gae_b
            advantages_b.insert(0, gae_b)
        advantages_b = torch.stack(advantages_b).squeeze()
        returns_b = advantages_b + torch.stack(values_b).squeeze()

        advantages_a_norm = (advantages_a - advantages_a.mean()) / (advantages_a.std() + 1e-8)
        advantages_b_norm = (advantages_b - advantages_b.mean()) / (advantages_b.std() + 1e-8)

        loss_actor_a = -((torch.stack(log_probs_a) * advantages_a_norm.detach()).mean() + config.ENTROPY_BETA * torch.stack(entropies_a).mean())
        loss_actor_b = -((torch.stack(log_probs_b) * advantages_b_norm.detach()).mean() + config.ENTROPY_BETA * torch.stack(entropies_b).mean())
        loss_critic_a = F.mse_loss(torch.stack(values_a).squeeze(), returns_a.detach())
        loss_critic_b = F.mse_loss(torch.stack(values_b).squeeze(), returns_b.detach())

        loss_a = loss_actor_a + 0.5 * loss_critic_a
        loss_b = loss_actor_b + 0.5 * loss_critic_b

        optimizer_a.zero_grad(); loss_a.backward(); optimizer_a.step()
        optimizer_b.zero_grad(); loss_b.backward(); optimizer_b.step()

        recent_rewards.append(rollout_reward)
        avg_reward = sum(recent_rewards) / len(recent_rewards) if recent_rewards else 0.0
        scheduler_a.step(avg_reward)
        scheduler_b.step(avg_reward)

        if update_step % 10 == 0:
            current_lr = optimizer_a.param_groups[0]['lr']
            print( f"Update #{update_step} | " f"Avg Reward: {avg_reward:.2f} | " f"LR: {current_lr:.1e} | " f"Loss A (act/crit): {loss_actor_a.item():.2f}/{loss_critic_a.item():.2f} | " f"Loss B (act/crit): {loss_actor_b.item():.2f}/{loss_critic_b.item():.2f}" )
            
        if update_step % config.SAVE_INTERVAL == 0 and update_step > 0:
            print(f"--- Saving model checkpoints at update #{update_step} ---")
            torch.save(agent_a.model.state_dict(), os.path.join(config.CHECKPOINT_DIR, f"oracle_update{update_step}.pth"))
            torch.save(agent_b.model.state_dict(), os.path.join(config.CHECKPOINT_DIR, f"vector_update{update_step}.pth"))
        
        update_step += 1

    if logger: logger.close()
    if visualizer: pygame.quit()
    print("Training finished.")

if __name__ == '__main__':
    train()

