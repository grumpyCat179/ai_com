# NEW_COMMUNICATION 🧠📡 — Emergent Communication Grid RL

A minimal, research-focused 2-agent reinforcement learning environment exploring **emergent communication** between a fully-observant Oracle and a partially-blind Puppet.

> Built for fast iteration, small-scale experiments, and surgical upgrades to intelligence—without rewriting the entire pipeline.

---

## 🎯 Core Idea

- **Agent A (Oracle)**:
  - Has full access to the grid.
  - Emits a discrete message of `MESSAGE_LENGTH` tokens from a fixed `VOCAB_SIZE`.
  - Can be configured for **autoregressive (GPT-style)** generation.

- **Agent B (Puppet)**:
  - Receives only partial vision (e.g., raycasts).
  - Interprets Oracle’s message + local view to navigate towards a marked target.

- Agents are jointly optimized via **PPO (Proximal Policy Optimization)**.

---

## 🧱 Project Structure

| File                  | Description |
|-----------------------|-------------|
| `main.py`             | Launches training loop |
| `train.py`            | Rollouts + PPO update logic |
| `agents.py`           | AgentA (Oracle) and AgentB (Puppet) wrappers |
| `models.py`           | Neural network definitions (MLP / Transformer backbones) |
| `config.py`           | Centralized config: PPO, environment, vocab, message settings |
| `environment.py`      | 2D grid world with reward shaping, wall collisions, target |
| `logger.py`           | CSV and console logging |
| `visualizer.py`       | Optional live rendering or log curve plots |
| `vocabulary.py`       | Token ↔ word mappings |

---

## ⚙️ Quickstart

```bash
# (optional) create virtual env
python -m venv venv && source venv/bin/activate  # or venv\Scripts\activate.bat on Windows

# install dependencies (basic)
pip install torch pygame numpy matplotlib

# run training
python main.py
