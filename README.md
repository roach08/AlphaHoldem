# AlphaHoldem

A deep reinforcement learning implementation of No-Limit Texas Hold'em poker based on the AlphaHoldem paper, featuring **Trinal-Clip PPO**, **K-Best Self-Play**, and **multidimensional state representation**.

## 🎯 Key Features

- **📄 Paper Implementation**: Faithful implementation of AlphaHoldem research paper
- **🧠 Trinal-Clip PPO**: Advanced PPO variant with dynamic value clipping for poker
- **🏆 K-Best Self-Play**: Maintains pool of best historical agents for diverse training
- **🎮 Multidimensional State**: Card and action tensors optimized for deep learning
- **📊 ELO Rating System**: Track agent performance and evolution over training
- **⚡ Stable Training**: Gradient clipping and loss stabilization techniques
- **🎯 Comprehensive Evaluation**: Test against multiple baseline strategies

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/nganteehee/AlphaHoldem.git
cd AlphaHoldem

# Install dependencies (minimal set for stability)
pip install torch>=2.0.0 torchvision>=0.15.0 numpy>=1.21.0 scipy>=1.7.0 tqdm>=4.64.0 pyyaml>=6.0 matplotlib>=3.5.0 seaborn>=0.11.0

# Install the package
pip install -e .
```

### Training

This project provides several configurations for different training goals:

**1. Sample Training (Fast, for Testing)**
Runs for a small number of iterations to verify the setup.
```bash
python scripts/train.py --config configs/config_sample.yaml --output-dir sample_run
```

**2. Main Training (Paper Specification)**
Uses the primary configuration for a full training run.
```bash
python scripts/train.py --config configs/config_main.yaml --output-dir main_run
```

**3. Reward Shaping (Improved Learning)**
Uses variance reduction to stabilize training. Recommended for better performance.
```bash
python scripts/train.py --config configs/config_reward_shaping.yaml --output-dir shaping_run
```

**4. Advanced Reward Shaping (Fastest Learning)**
Combines all reward shaping techniques for the most guided training.
```bash
python scripts/train.py --config configs/config_advanced_shaping.yaml --output-dir advanced_run
```


### Evaluation

**Evaluate a Trained Model:**

To evaluate, you must provide the path to the trained model and **the configuration file used during its training**.

```bash
# Example: Evaluate a model from the 'main_run'
python scripts/validate.py --model main_run/agent_pool/main_agent_iter_XXXX.pt --config main_run/config.yaml --games 200
```

## 📋 Configuration

The configuration files have been streamlined to only include parameters that are actively used by the program.

### 🔧 Configuration Files

**`configs/config_fast_test.yaml`** - Fast testing (100 iterations):
```yaml
training:
  iterations: 100
  batch_size: 512
  learning_rate: 0.0003
  gamma: 0.999
  gae_lambda: 0.95
  ppo_epsilon: 0.2
  trinal_clip_delta1: 3
  agent_pool_size: 8
  k_best: 5
  elo_k_factor: 32.0
  elo_initial_rating: 1500.0
  min_games_for_rating: 10
  envs_per_thread: 32
  eval_interval: 25
  log_interval: 5

model:
  card_channels: 6
  action_channels: 24
  conv_channels: 64
  num_resnet_blocks: 3
  fc_hidden_sizes: [512, 256]
  num_actions: 9
  dropout_rate: 0.1

environment:
  starting_chips: 10000
  big_blind: 100
  small_blind: 50
  normalize_rewards: true
  reward_scale: 0.01

paths:
  checkpoints_dir: "checkpoints"
  models_dir: "agent_pool"
  logs_dir: "logs"

hardware:
  device: "cuda"
```

## 📊 Expected Results

### Training Progress
- **Loss**: Should stabilize in a reasonable range.
- **Agent Pool**: Grows every iteration, adding a new historical snapshot.
- **ELO Evolution**: Max ELO should improve from 1500 as training progresses.
- **Games**: Thousands of agent vs agent games for diversity.


*Note: Paper-correct implementation achieves competitive performance even with minimal training*

## 🏗️ Architecture

### Core Components

1. **🎮 Game Environment** (`alphaholdem/game/`)
   - No-Limit Texas Hold'em implementation
   - Multidimensional state representation (6 card channels + 24 action channels)
   - Proper action masking and reward calculation

2. **🧠 Neural Network** (`alphaholdem/models/`)
   - ResNet-based architecture (paper specification)
   - 7.0M parameters (1.8M ConvNet + 6.8M FC layers)
   - Actor-critic heads for policy and value estimation

3. **🏋️ Training** (`alphaholdem/training/`)
   - **Trinal-Clip PPO**: Advanced PPO with dynamic value clipping
   - **K-Best Self-Play**: Agent pool management with ELO ratings
   - **Experience Buffer**: Efficient replay buffer management
   - **Gradient Clipping**: Prevents training instability

4. **📈 Evaluation** (`alphaholdem/evaluation/`)
   - Multiple baseline opponents (Random, Call Station, Tight Aggressive)
   - Statistical significance testing
   - Performance metrics (mBB/h, win rate, confidence intervals)

## 🔬 Paper Implementation Details

### Trinal-Clip PPO Loss
```python
# Policy loss with additional clipping for negative advantage
L_tcp = E[clip(r_t(θ), clip(r_t(θ), 1-ε, 1+ε), δ1) * A_t]

# Value loss with dynamic clipping based on chip amounts
L_tcv = E[(clip(R_t^γ, -δ2, δ3) - V_θ(s))^2]
```

### K-Best Self-Play Algorithm (Paper-Correct)
1. **ONE main agent** trains continuously
2. **Historical snapshots** of main agent saved to pool every N iterations
3. **K best snapshots** selected as opponents based on ELO ratings
4. **Main agent** plays against its own historical versions
5. **Experience generated** from main agent vs historical snapshots
6. **PPO updates** applied to main agent only

### Multidimensional State Representation
- **Card Tensor**: 6 channels × 4×13 (suits×ranks)
  - Hole cards, flop, turn, river, all public, all cards
- **Action Tensor**: 24 channels × 4×nb (players×betting options)
  - Historical actions across all betting rounds


## 📁 File Structure

```
alphaholdem/
├── alphaholdem/           # Main package
│   ├── game/             # Texas Hold'em game logic
│   ├── models/           # ResNet-based neural networks
│   ├── training/         # Trinal-Clip PPO and K-Best Self-Play
│   ├── evaluation/       # Baseline opponents and metrics
│   └── utils/            # Utilities (no MPI dependencies)
├── scripts/              # Training and evaluation scripts
│   ├── train.py          # Main training script
│   └── validate.py       # Model evaluation script
├── config.yaml           # Paper-specified configuration
├── requirements.txt      # Minimal dependencies (8 packages)
└── README.md             # This file
```
