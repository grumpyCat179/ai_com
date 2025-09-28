# logger.py
# Logs simulation data to a unique, timestamped CSV file.

import csv
import os
import datetime
from vocabulary import VOCABULARY

class DataLogger:
    def __init__(self, log_dir):
        # Ensure the log directory exists
        os.makedirs(log_dir, exist_ok=True)
        
        # Create a unique filename with a timestamp
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filepath = os.path.join(log_dir, f"log_{timestamp}.csv")
        
        self.file = open(filepath, 'w', newline='')
        self.writer = csv.writer(self.file)
        
        self.header = [
            "episode", "tick", "grid_size", "oracle_message_words", "vector_action", 
            "vector_pos_x", "vector_pos_y", "target_pos_x", "target_pos_y",
            "reward", "total_score", "oracle_value_estimate", "vector_value_estimate"
        ]
        self.writer.writerow(self.header)

    def log_tick(self, episode, tick, grid_size, message_tokens, action, agent_pos, 
                 target_pos, reward, total_score, value_a, value_b):
        """Logs a single tick of the simulation."""
        
        message_words = ' '.join([VOCABULARY[t] for t in message_tokens])
        
        row = [
            episode, tick, grid_size, message_words, action,
            agent_pos[1], agent_pos[0], # Inverting for standard (x, y)
            target_pos[1], target_pos[0],
            f"{reward:.4f}", f"{total_score:.4f}",
            f"{value_a.item():.4f}", f"{value_b.item():.4f}"
        ]
        self.writer.writerow(row)

    def close(self):
        """Closes the CSV file."""
        self.file.close()
