# models.py
# Defines the neural network architectures for the agents.

import torch
import torch.nn as nn
import math
import config

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1025):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return x

class SpeakerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.d_model = config.EMBED_DIM
        self.score_token = nn.Parameter(torch.randn(1, 1, self.d_model))
        self.score_embedding = nn.Linear(2, self.d_model)
        self.grid_embedding = nn.Linear(3, self.d_model)
        self.pos_encoder = PositionalEncoding(self.d_model, max_len=32*32 + 1) # Max grid size + 1
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=config.NUM_HEADS, 
            dim_feedforward=config.D_FF, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.NUM_LAYERS)
        
        self.policy_head = nn.Linear(self.d_model, config.VOCAB_SIZE)
        self.value_head = nn.Linear(self.d_model, 1)

    def forward(self, grid_state, scores):
        batch_size = grid_state.size(0)
        
        grid_flat = grid_state.permute(0, 2, 3, 1).reshape(batch_size, -1, 3)
        embedded_grid = self.grid_embedding(grid_flat)
        
        embedded_scores = self.score_embedding(scores).unsqueeze(1)
        final_score_token = self.score_token + embedded_scores
        
        full_sequence = torch.cat([final_score_token, embedded_grid], dim=1)
        pos_encoded_sequence = self.pos_encoder(full_sequence)
        
        encoder_output = self.transformer_encoder(pos_encoded_sequence)
        state_representation = encoder_output[:, 0]
        
        logits = self.policy_head(state_representation).unsqueeze(1).repeat(1, config.MESSAGE_LENGTH, 1)
        value = self.value_head(state_representation)
        
        return logits, value

class PuppetModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.d_model = config.EMBED_DIM
        self.token_embedding = nn.Embedding(config.VOCAB_SIZE, self.d_model)
        self.pos_encoder = PositionalEncoding(self.d_model, max_len=config.MESSAGE_LENGTH)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=config.NUM_HEADS,
            dim_feedforward=config.D_FF, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.NUM_LAYERS)
        self.policy_head = nn.Linear(self.d_model, config.NUM_ACTIONS)
        self.value_head = nn.Linear(self.d_model, 1)

    def forward(self, token_sequence):
        embedded_seq = self.token_embedding(token_sequence)
        pos_encoded_seq = self.pos_encoder(embedded_seq)
        output = self.transformer_encoder(pos_encoded_seq)
        sequence_representation = output.mean(dim=1)
        action_logits = self.policy_head(sequence_representation)
        value = self.value_head(sequence_representation)
        return action_logits, value
