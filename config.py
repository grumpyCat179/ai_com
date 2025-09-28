# config.py
# Central configuration file for hyperparameters and settings.

import torch
import os
from vocabulary import VOCABULARY

# --- Core Settings ---
GRID_SIZE = 8
NUM_ACTIONS = 9 # 8 directions + idle

# --- Model & Training Hyperparameters ---
EMBED_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 4
D_FF = 256
LEARNING_RATE = 1e-4      
GAMMA = 0.99              
GAE_LAMBDA = 0.95           
ROLLOUT_STEPS = 128         
TIME_PENALTY = -0.4         
MARKED_CELL_REWARD = 10.0   
ENTROPY_BETA = 0.01
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Adaptive Learning Rate Scheduler Settings ---
SCHEDULER_SETTINGS = {
    'mode': 'max',
    'factor': 0.5,
    'patience': 50,
    'threshold': 0.01,
    'cooldown': 20,
    'min_lr': 1e-6,
}

# --- Environment Generation ---
NUM_INTERNAL_WALLS = 0
MIN_WALL_LENGTH = 0
MAX_WALL_LENGTH = 0

# --- Research & Logging ---
LOGGING_ENABLED = True
SAVE_INTERVAL = 500
CHECKPOINT_DIR = "checkpoints"
LOG_DIR = "logs"
VISUALIZATION_ENABLED = True
# --- FINAL FIX: Window size is now rectangular to accommodate the side panel ---
WINDOW_HEIGHT = 800 # The height determines the size of the square grid panel

# --- Communication Protocol ---
VOCAB_SIZE = len(VOCABULARY)
MESSAGE_LENGTH = 10

# --- Colors ---
BACKGROUND_COLOR = (10, 10, 10)
WALL_COLOR = (100, 100, 100)
AGENT_B_COLOR = (255, 0, 0)
MARKED_CELL_COLOR = (128, 0, 128)

# Colors for the info panel
INFO_PANEL_BG = (25, 25, 35)
TEXT_COLOR = (230, 230, 230)
TEXT_HEADER_COLOR = (100, 150, 255)
TEXT_HIGHLIGHT_COLOR = (255, 255, 100)
GRAPH_LINE_COLOR = (0, 200, 200)
GRAPH_BG_COLOR = (15, 15, 25)

# --- LOAD SAVED MODELS ---
LOAD_MODELS = False
ORACLE_MODEL_PATH = None
VECTOR_MODEL_PATH = None