# agents.py
# Wrappers around the models to handle acting in the environment.

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from models import SpeakerModel, PuppetModel
import config

class AgentA:
    """ The Oracle Agent (Speaker). """
    def __init__(self):
        self.model = SpeakerModel().to(config.DEVICE)

    def act(self, grid_state, scores):
        # --- REMOVED: torch.no_grad() and .eval() to allow for gradient tracking ---
        grid_state_batch = grid_state.unsqueeze(0).to(config.DEVICE)
        scores_batch = torch.tensor([scores], dtype=torch.float32).to(config.DEVICE)
        
        logits, value = self.model(grid_state_batch, scores_batch)
        
        probs = F.softmax(logits.squeeze(0), dim=-1)
        dist = Categorical(probs)
        tokens = dist.sample()
        
        log_probs = dist.log_prob(tokens).sum()
        entropy = dist.entropy().sum()
        
        return tokens.tolist(), log_probs, value.squeeze(), entropy


class AgentB:
    """ The Vector Agent (Puppet). """
    def __init__(self):
        self.model = PuppetModel().to(config.DEVICE)

    def act(self, token_sequence):
        # --- REMOVED: torch.no_grad() and .eval() to allow for gradient tracking ---
        if isinstance(token_sequence, list):
            token_batch = torch.tensor([token_sequence], dtype=torch.long).to(config.DEVICE)
        else:
            token_batch = token_sequence.unsqueeze(0).to(config.DEVICE)
        
        logits, value = self.model(token_batch)
        
        probs = F.softmax(logits, dim=-1)
        dist = Categorical(probs)
        action = dist.sample()
        
        log_prob = dist.log_prob(action)
        entropy = dist.entropy().sum()
        
        return action.item(), log_prob.squeeze(), value.squeeze(), entropy, probs.squeeze()

