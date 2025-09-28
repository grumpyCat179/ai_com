# environment.py
# Updated to support a single, persistent map.

import torch
import numpy as np
import random
import config

class GridEnvironment:
    """
    Manages the 2D grid world. The grid map is now generated only once.
    """
    def __init__(self, grid_size):
        self.grid_size = grid_size
        self.WALL_CHANNEL = 0
        self.AGENT_B_CHANNEL = 1
        self.MARKED_CELL_CHANNEL = 2
        self.NUM_CHANNELS = 3
        self.actions = {
            0: (0, 0), 1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1),
            5: (-1, -1), 6: (-1, 1), 7: (1, -1), 8: (1, 1),
        }
        self.agent_b_pos = None
        self.marked_cell_pos = None
        self.grid_state = torch.zeros(
            (self.NUM_CHANNELS, self.grid_size, self.grid_size),
            dtype=torch.float32
        )
        # --- NEW: Generate the map once on initialization ---
        self.generate_map()

    def generate_map(self):
        """Creates the outer and inner walls for the map. Called only once."""
        print("--- Generating a new persistent map layout ---")
        self.grid_state[self.WALL_CHANNEL].zero_() # Clear any previous walls
        self._create_walls()
        self._create_internal_walls()

    def _create_walls(self):
        self.grid_state[self.WALL_CHANNEL, 0, :] = 1.0
        self.grid_state[self.WALL_CHANNEL, self.grid_size - 1, :] = 1.0
        self.grid_state[self.WALL_CHANNEL, :, 0] = 1.0
        self.grid_state[self.WALL_CHANNEL, :, self.grid_size - 1] = 1.0
        
    def _create_internal_walls(self):
        for _ in range(config.NUM_INTERNAL_WALLS):
            if config.MAX_WALL_LENGTH < config.MIN_WALL_LENGTH: continue
            wall_len = random.randint(config.MIN_WALL_LENGTH, config.MAX_WALL_LENGTH)
            start_x = random.randint(1, self.grid_size - 2)
            start_y = random.randint(1, self.grid_size - 2)
            
            if random.random() < 0.5:
                # Horizontal wall
                x, y = start_x, start_y
                for i in range(wall_len):
                    if 1 <= x + i < self.grid_size - 1:
                        self.grid_state[self.WALL_CHANNEL, y, x + i] = 1.0
            else:
                # Vertical wall
                x, y = start_x, start_y
                for i in range(wall_len):
                    if 1 <= y + i < self.grid_size - 1:
                        self.grid_state[self.WALL_CHANNEL, y + i, x] = 1.0

    def _get_valid_spawn_positions(self):
        return (self.grid_state[self.WALL_CHANNEL] == 0).nonzero(as_tuple=False).tolist()

    def _spawn_marked_cell(self):
        # Clear previous marked cell
        if self.marked_cell_pos:
            self.grid_state[self.MARKED_CELL_CHANNEL, self.marked_cell_pos[0], self.marked_cell_pos[1]] = 0.0
        
        valid_positions = self._get_valid_spawn_positions()
        
        # Avoid spawning on top of the agent
        if self.agent_b_pos in valid_positions:
            valid_positions.remove(self.agent_b_pos)
        
        if not valid_positions: return # Cannot spawn if no valid spots
        
        spawn_idx = np.random.choice(len(valid_positions))
        self.marked_cell_pos = valid_positions[spawn_idx]
        self.grid_state[self.MARKED_CELL_CHANNEL, self.marked_cell_pos[0], self.marked_cell_pos[1]] = 1.0

    def reset(self):
        """
        Resets agent and target positions on the existing map without changing walls.
        """
        # --- MODIFIED: Clear only agent and marked cell channels, not walls ---
        self.grid_state[self.AGENT_B_CHANNEL].zero_()
        self.grid_state[self.MARKED_CELL_CHANNEL].zero_()

        valid_positions = self._get_valid_spawn_positions()
        
        if not valid_positions: # Handle case of fully blocked grid
             self.generate_map() # Regenerate the map if it's invalid
             valid_positions = self._get_valid_spawn_positions()

        # Spawn Agent B
        agent_spawn_idx = np.random.choice(len(valid_positions))
        self.agent_b_pos = valid_positions[agent_spawn_idx]
        self.grid_state[self.AGENT_B_CHANNEL, self.agent_b_pos[0], self.agent_b_pos[1]] = 1.0
        
        # Spawn the marked cell
        self._spawn_marked_cell()
        
        return self.grid_state.clone()

    def step(self, action):
        move = self.actions.get(action, (0,0))
        new_pos = [self.agent_b_pos[0] + move[0], self.agent_b_pos[1] + move[1]]

        # Check for wall collision
        if self.grid_state[self.WALL_CHANNEL, new_pos[0], new_pos[1]] == 1.0:
            new_pos = self.agent_b_pos # Stay in place if there's a wall
        
        # Update agent position on the grid
        self.grid_state[self.AGENT_B_CHANNEL, self.agent_b_pos[0], self.agent_b_pos[1]] = 0.0
        self.agent_b_pos = new_pos
        self.grid_state[self.AGENT_B_CHANNEL, self.agent_b_pos[0], self.agent_b_pos[1]] = 1.0

        done = False
        reward = config.TIME_PENALTY
        
        if self.agent_b_pos == self.marked_cell_pos:
            reward += config.MARKED_CELL_REWARD
            self._spawn_marked_cell() # Respawn the target in a new location

        return self.grid_state.clone(), reward, done