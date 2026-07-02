"""
Self-Play Training System for AlphaHoldem.

Implements the complete self-play training loop with:
- Parallel environment execution
- K-Best agent pool management
- Experience collection and PPO updates
- Distributed training support
"""

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import time
import logging
from pathlib import Path
import yaml
from tqdm import tqdm

from ..models.network import AlphaHoldemNet
from ..environment.hunl_env import HUNLEnvironment
from .ppo_loss import TrinaClipPPO, GAECalculator
from .experience_buffer import Experience, OnPolicyRolloutBuffer
from .agent_pool import AgentPool
from ..utils.logging import setup_logger
from ..utils.metrics import MetricsTracker


class SelfPlayWorker:
    """Worker process for parallel self-play game generation."""

    def __init__(self, worker_id: int, config: Dict[str, Any], device: str = 'cuda'):
        self.worker_id = worker_id
        self.config = config
        self.device = device

        # Initialize environment
        self.env = HUNLEnvironment(
            starting_chips=config['environment']['starting_chips'],
            big_blind=config['environment']['big_blind'],
            small_blind=config['environment']['small_blind'],
            normalize_rewards=config['environment']['normalize_rewards'],
            reward_scale=config['environment']['reward_scale'],
            reward_shaping=config['environment'].get('reward_shaping', False),
            intermediate_rewards=config['environment'].get('intermediate_rewards', False),
            discipline_rewards=config['environment'].get('discipline_rewards', False),
        )

        # Game statistics
        self.games_played = 0
        self.total_rewards = [0.0, 0.0]

    def play_games(self, model_state_dict: Dict, opponent_state_dicts: List[Optional[Dict]],
                  opponent_ids: List[Optional[str]], num_games: int) -> List[Dict[str, Any]]:
        """
        Play multiple games against various opponents and collect experience data.

        Args:
            model_state_dict: Main agent model state
            opponent_state_dicts: List of opponent model states (None for self-play)
            opponent_ids: List of opponent IDs corresponding to the state dicts
            num_games: Number of games to play

        Returns:
            List of game experience dictionaries, including opponent_id for each game
        """
        # Load main model on the trainer-selected device.
        device = self.device

        main_model = AlphaHoldemNet(**self.config['model'], verbose=False)
        main_model.load_state_dict(model_state_dict)
        main_model.to(device)
        main_model.eval()

        # Load unique opponent models to avoid redundant loading
        unique_opponent_models = {}
        for opponent_id, opponent_state_dict in zip(opponent_ids, opponent_state_dicts):
            if opponent_id and opponent_id not in unique_opponent_models:
                if opponent_state_dict:
                    opponent_model = AlphaHoldemNet(**self.config['model'], verbose=False)
                    opponent_model.load_state_dict(opponent_state_dict)
                    opponent_model.to(device)
                    opponent_model.eval()
                    unique_opponent_models[opponent_id] = opponent_model
                else:
                    unique_opponent_models[opponent_id] = main_model # Should not happen if id is not None

        game_experiences = []

        for game_idx in range(num_games):
            opponent_id = opponent_ids[game_idx]
            if opponent_id:
                opponent_model = unique_opponent_models.get(opponent_id, main_model)
            else:
                opponent_model = main_model # Self-play

            # Randomly assign positions
            main_player = np.random.randint(2)
            models = [main_model, opponent_model]
            if main_player == 1:
                models = [opponent_model, main_model]

            # Play single game
            experience = self._play_single_game(models, main_player)
            experience['opponent_id'] = opponent_id  # Add opponent_id to the result
            game_experiences.append(experience)

            self.games_played += 1

        return game_experiences

    def _play_single_game(self, models: List[nn.Module],
                         main_player: int) -> Dict[str, Any]:
        """Play a single game and collect experience."""
        # Reset environment
        card_tensor, action_tensor = self.env.reset()

        # Game data collection
        experiences = {
            'card_tensors': [],
            'action_tensors': [],
            'actions': [],
            'rewards': [],
            'values': [],
            'log_probs': [],
            'dones': [],
            'chips_placed_player': [],
            'chips_placed_opponent': [],
            'action_masks': [],
            'players': []  # Track which player made each action
        }

        done = False
        step_count = 0
        info = {}
        max_steps = 128  # Prevent infinite games

        while not done and step_count < max_steps:
            current_player = self.env.current_player
            model = models[current_player]

            # Get legal actions
            legal_actions = self.env.get_legal_actions()
            action_mask = self.env.get_action_mask()

            if not legal_actions:
                break

            # Get model prediction - convert to PyTorch tensors with proper device
            with torch.no_grad():
                # Convert numpy arrays to PyTorch tensors and move to device
                if isinstance(card_tensor, np.ndarray):
                    card_tensor_batch = torch.from_numpy(card_tensor).float().unsqueeze(0).to(self.device)
                else:
                    card_tensor_batch = card_tensor.float().unsqueeze(0).to(self.device)

                if isinstance(action_tensor, np.ndarray):
                    action_tensor_batch = torch.from_numpy(action_tensor).float().unsqueeze(0).to(self.device)
                else:
                    action_tensor_batch = action_tensor.float().unsqueeze(0).to(self.device)

                if isinstance(action_mask, np.ndarray):
                    action_mask_batch = torch.from_numpy(action_mask).float().unsqueeze(0).to(self.device)
                else:
                    action_mask_batch = action_mask.float().unsqueeze(0).to(self.device)

                action, log_prob, value = model.act(
                    card_tensor_batch, action_tensor_batch,
                    action_mask_batch, deterministic=False
                )

                action = action.item()
                log_prob = log_prob.item()
                value = value.item()

            # Store experience (only for main player) - convert numpy to tensors
            is_main_turn = current_player == main_player
            if current_player == main_player:
                # Convert numpy arrays to tensors before storing
                card_tensor_torch = torch.from_numpy(card_tensor).float() if isinstance(card_tensor, np.ndarray) else card_tensor
                action_tensor_torch = torch.from_numpy(action_tensor).float() if isinstance(action_tensor, np.ndarray) else action_tensor
                action_mask_torch = torch.from_numpy(action_mask).float() if isinstance(action_mask, np.ndarray) else action_mask

                experiences['card_tensors'].append(card_tensor_torch.clone())
                experiences['action_tensors'].append(action_tensor_torch.clone())
                experiences['actions'].append(action)
                experiences['values'].append(value)
                experiences['log_probs'].append(log_prob)
                experiences['action_masks'].append(action_mask_torch.clone())
                experiences['players'].append(current_player)

                # Track chips placed by each player for dynamic clipping
                # Initialize with zero - will be updated after action is taken
                experiences['chips_placed_player'].append(0.0)
                experiences['chips_placed_opponent'].append(0.0)

            # Execute action
            (card_tensor, action_tensor), reward, done, info = self.env.step(action)

            # Update chips placed information for dynamic clipping
            if is_main_turn and len(experiences['chips_placed_player']) > 0:
                # Get total chips placed by each player from game state
                game_state = self.env.game.get_game_state()

                # Calculate total chips placed this hand (starting chips - current chips)
                # But ensure values are positive and reasonable
                starting_chips = self.env.starting_chips
                current_stacks = game_state['player_stacks']

                # Chips placed = max(0, starting_chips - current_chips)
                # This represents how much each player has put into the pot
                chips_placed_p0 = max(0, starting_chips - current_stacks[0])
                chips_placed_p1 = max(0, starting_chips - current_stacks[1])

                # Cap at reasonable values (max 2x starting chips for safety)
                max_chips = starting_chips * 2
                chips_placed_p0 = min(chips_placed_p0, max_chips)
                chips_placed_p1 = min(chips_placed_p1, max_chips)

                main_chips = chips_placed_p0 if main_player == 0 else chips_placed_p1
                opponent_chips = chips_placed_p1 if main_player == 0 else chips_placed_p0

                # Update the last main-agent entry with actual chip amounts
                experiences['chips_placed_player'][-1] = float(main_chips)
                experiences['chips_placed_opponent'][-1] = float(opponent_chips)

            # Store the dense reward for the main player's turn
            if current_player == main_player:
                experiences['rewards'].append(reward)
                experiences['dones'].append(done)

            step_count += 1

        # Post-game processing: Determine final outcome
        final_stacks = info.get('final_stacks', self.env.game.player_stacks)

        # Ensure all experience lists have the same length
        min_len = min(len(lst) for lst in experiences.values() if isinstance(lst, list))
        for key in experiences:
            if isinstance(experiences[key], list):
                experiences[key] = experiences[key][:min_len]

        main_player_reward = final_stacks[main_player] - self.env.stacks_at_hand_start[main_player]

        terminal_reward = self._terminal_reward_for_player(main_player, final_stacks)
        completed_naturally = bool(done)
        if completed_naturally and experiences['actions']:
            # If the opponent ended the hand, attach the terminal payoff to the
            # main agent's last decision so GAE sees a true terminal transition.
            if not experiences['dones'][-1]:
                experiences['rewards'][-1] += terminal_reward
                experiences['dones'][-1] = True
            else:
                experiences['dones'][-1] = True

        # Ensure all experience lists have the same length after terminal repair
        min_len = min(len(lst) for lst in experiences.values() if isinstance(lst, list))
        for key in experiences:
            if isinstance(experiences[key], list):
                experiences[key] = experiences[key][:min_len]

        # Determine game result for ELO calculation (win/loss/tie)
        if main_player_reward > 0:
            main_player_result = 1.0  # Win
        elif main_player_reward < 0:
            main_player_result = 0.0  # Loss
        else:
            main_player_result = 0.5  # Tie

        return {
            'experiences': experiences,
            'game_result': main_player_result,
            'main_player': main_player,
            'final_stacks': final_stacks,
            'chips_won': main_player_reward,
            'steps': step_count,
            'completed_naturally': completed_naturally,
        }

    def _terminal_reward_for_player(self, player_id: int, final_stacks: List[int]) -> float:
        """Return terminal payoff in the same scale used by the environment."""
        raw_reward = final_stacks[player_id] - self.env.stacks_at_hand_start[player_id]
        if self.env.reward_shaping:
            pot_size = max(self.env.game.get_game_state().get("pot_size", self.env.big_blind), self.env.big_blind)
            terminal_reward = raw_reward / pot_size
        else:
            terminal_reward = raw_reward / self.env.big_blind

        terminal_reward = max(-10.0, min(10.0, terminal_reward))
        if self.env.normalize_rewards:
            terminal_reward *= self.env.reward_scale
        return float(terminal_reward)


class SelfPlayTrainer:
    """
    Main self-play training system for AlphaHoldem.

    Coordinates parallel game generation, experience collection,
    and model updates using K-Best self-play.
    """

    def __init__(self, config_path: str, device: str = 'cuda'):
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.device = device

        # Initialize components (verbose=True for main model only)
        self.model = AlphaHoldemNet(**self.config['model'], verbose=True).to(device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config['training']['learning_rate']
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=self.config['training']['iterations']
        )

        # Training components
        self.ppo_loss = TrinaClipPPO(
            epsilon=self.config['training']['ppo_epsilon'],
            delta1=self.config['training']['trinal_clip_delta1'],
            entropy_coef=self.config['training']['entropy_coef'],
            normalize_advantages=False,  # FIXED: Disable advantage normalization per paper
            reward_scale=self.config['environment']['reward_scale']  # Pass reward scale for dynamic clipping
        )

        self.gae_calculator = GAECalculator(
            gamma=self.config['training']['gamma'],
            gae_lambda=self.config['training']['gae_lambda']
        )

        self.rollout_buffer = OnPolicyRolloutBuffer(
            gae_calculator=self.gae_calculator,
            device=device
        )

        self.agent_pool = AgentPool(
            max_pool_size=self.config['training']['agent_pool_size'],
            min_games_for_rating=self.config['training']['min_games_for_rating'],
            save_directory=self.config['paths']['models_dir'],
            elo_k_factor=self.config['training']['elo_k_factor'],
            initial_rating=self.config['training']['elo_initial_rating']
        )

        # Metrics and logging
        self.metrics_tracker = MetricsTracker()
        self.logger = setup_logger('SelfPlayTrainer', self.config['paths']['logs_dir'])


        # Intervals
        self.log_interval = self.config['training'].get('log_interval', 50)
        self.save_interval = self.config['training'].get('save_interval', 25)  # For agent pool snapshots
        self.checkpoint_interval = self.config['training'].get('checkpoint_interval', 100)  # For full state checkpoints

        # Training state
        self.current_iteration = -1
        self.total_games_played = 0
        self.best_model_path = None

        # FIXED: Track main agent's ELO rating separately
        self.main_agent_elo = self.config['training']['elo_initial_rating']
        self.main_agent_games_played = 0
        self.main_agent_wins = 0
        self.main_agent_chips_won = 0.0
        self.last_opponent_id = None  # Track which opponent was selected

        # Create save directories
        Path(self.config['paths']['checkpoints_dir']).mkdir(parents=True, exist_ok=True)
        Path(self.config['paths']['models_dir']).mkdir(parents=True, exist_ok=True)

        # Initialize agent pool with initial historical snapshot (K-Best Self-Play)
        # Paper: Pool contains historical versions of the main agent
        if len(self.agent_pool.agents) == 0:
            self.agent_pool.add_historical_snapshot(
                self.model.state_dict(),
                iteration=0,
                performance_metrics={'initial_snapshot': True}
            )

    def train(self, num_iterations: int):
        """
        Main training loop.

        Args:
            num_iterations: Number of training iterations to run
        """
        start_iteration = self.current_iteration + 1
        if start_iteration >= num_iterations:
            self.logger.info(
                f"Training already reached target iteration {num_iterations}; "
                f"current iteration is {self.current_iteration}."
            )
            return

        self.logger.info(f"Starting training from iteration {start_iteration} to {num_iterations - 1}")

        # Create progress bar
        pbar = tqdm(range(start_iteration, num_iterations), desc="Training", unit="iter")

        for iteration in pbar:
            self.current_iteration = iteration

            # Generate self-play games
            game_data, opponent_elos, unique_opponents_count = self._generate_self_play_games()

            # Process current-iteration on-policy rollout
            rollout_batch, wins_this_iter, average_reward, rollout_size = self._process_game_experiences(game_data)

            # Update model using only the current main-agent rollout
            training_stats = {}
            min_rollout_size = self.config['training'].get('min_rollout_size', 1)
            if rollout_batch and rollout_size >= min_rollout_size:
                training_stats = self._update_model(rollout_batch)
            elif rollout_size < min_rollout_size:
                self.logger.warning(
                    f"Skipping PPO update at iteration {iteration}: rollout_size={rollout_size} "
                    f"is smaller than min_rollout_size={min_rollout_size}"
                )


            # Update metrics for this iteration
            iteration_metrics = {
                'average_reward': average_reward,
                'win_rate': wins_this_iter / len(game_data) if len(game_data) > 0 else 0.0,
                'games_played': len(game_data),
                'rollout_size': rollout_size,
                'learning_rate': self.scheduler.get_last_lr()[0],
                **training_stats  # Add model stats if they exist
            }
            self.metrics_tracker.update_training_metrics(iteration_metrics, iteration)

            # Decoupled saving for agent pool snapshots and full checkpoints
            if iteration > 0:
                # Add a snapshot of the model weights to the agent pool
                if iteration % self.save_interval == 0:
                    self._update_agent_pool()

                # Save a full training checkpoint less frequently
                if iteration % self.checkpoint_interval == 0:
                    self._save_checkpoint()

            # Evaluation and logging
            if iteration > 0 and iteration % self.config['training']['eval_interval'] == 0:
                self._evaluate_and_log()

            # Update progress bar with detailed info
            pool_stats = self.agent_pool.get_pool_statistics()

            # Calculate new metrics
            win_rate_iter = wins_this_iter / len(game_data) if len(game_data) > 0 else 0

            pbar_desc = f"Iter {iteration:4d}"
            if training_stats:
                pbar_desc += f" | Loss: {training_stats.get('total_loss', 0):.3f}"
                pbar_desc += f" | P: {training_stats.get('policy_loss', 0):.3f}"
                pbar_desc += f" | V: {training_stats.get('value_loss', 0):.3f}"
                pbar_desc += f" | E: {training_stats.get('entropy', 0):.3f}"

            pbar_desc += f" | Main ELO: {self.main_agent_elo:.0f}"
            pbar_desc += f" | Win Rate: {win_rate_iter:.0%}"
            pbar_desc += f" | Pool: {pool_stats['pool_size']}"
            pbar_desc += f" | Rollout: {rollout_size}"

            # Enhanced logging for debugging
            if training_stats and iteration % self.config['training']['log_interval'] == 0:
                self.logger.info(f"=== Iteration {iteration} Detailed Stats ===")
                self.logger.info(f"Loss Components - Total: {training_stats.get('total_loss', 0):.4f}, "
                               f"Policy: {training_stats.get('policy_loss', 0):.4f}, "
                               f"Value: {training_stats.get('value_loss', 0):.4f}, "
                               f"Entropy: {training_stats.get('entropy', 0):.4f}")
                self.logger.info(f"Advantage Stats - Mean: {training_stats.get('advantage_mean', 0):.4f}, "
                               f"Std: {training_stats.get('advantage_std', 0):.4f}, "
                               f"Min: {training_stats.get('advantage_min', 0):.4f}, "
                               f"Max: {training_stats.get('advantage_max', 0):.4f}")
                self.logger.info(f"Clipping Stats - δ2 (player): {training_stats.get('delta2_mean', 0):.4f}, "
                               f"δ3 (opponent): {training_stats.get('delta3_mean', 0):.4f}")
                self.logger.info(f"Returns - Mean: {training_stats.get('returns_mean', 0):.4f}, "
                               f"Std: {training_stats.get('returns_std', 0):.4f}")
                self.logger.info(f"Training - Win Rate: {win_rate_iter:.1%}, "
                               f"Avg Reward: {average_reward:.4f}, "
                               f"Games: {len(game_data)}, "
                               f"Rollout: {rollout_size}")
                self.logger.info(f"Agent Pool - Size: {pool_stats['pool_size']}, "
                               f"Avg ELO: {pool_stats.get('average_rating', 0):.1f}, "
                               f"Max ELO: {pool_stats.get('max_rating', 0):.1f}")
                self.logger.info("=" * 50)

            pbar.set_description(pbar_desc)

        self.logger.info("Training completed")

    def _generate_self_play_games(self) -> Tuple[List[Dict[str, Any]], List[float], int]:
        """Generate self-play games, playing envs_per_thread games against each K-best opponent."""
        games_per_opponent = self.config['training']['envs_per_thread']
        k_best = self.config['training']['k_best']

        # Get the top K agents from the pool
        k_best_agents = self.agent_pool.get_best_agents(k=k_best)

        opponent_state_dicts = []
        opponent_ids = []
        opponent_elos = []
        opponents_for_games = []

        if not k_best_agents:
            total_games = games_per_opponent
            # If no opponents, play against self
            if self.current_iteration % self.config['training']['log_interval'] == 0:
                self.logger.info(f"No opponents available. Main agent (ELO: {self.main_agent_elo:.1f}) will play {total_games} games against itself.")
            for _ in range(total_games):
                opponent_state_dicts.append(None)
                opponent_ids.append(None)
                opponent_elos.append(self.main_agent_elo) # Opponent is self
        else:
            # Schedule games_per_opponent against each of the K-best agents
            for opponent_agent in k_best_agents:
                for _ in range(games_per_opponent):
                    opponents_for_games.append(opponent_agent)

            np.random.shuffle(opponents_for_games) # Shuffle to mix up the order of games

            for opponent_agent in opponents_for_games:
                opponent_state_dict = self.agent_pool.load_agent_model(opponent_agent.agent_id, self.device)
                opponent_state_dicts.append(opponent_state_dict)
                opponent_ids.append(opponent_agent.agent_id)
                opponent_elos.append(opponent_agent.elo_rating)

            # Log a summary of opponents for this iteration
            if self.current_iteration % self.config['training']['log_interval'] == 0:
                opponent_summary = {}
                for opponent_agent in opponents_for_games:
                    key = f"{opponent_agent.agent_id} (ELO: {opponent_agent.elo_rating:.0f})"
                    opponent_summary[key] = opponent_summary.get(key, 0) + 1
                log_message = f"Main agent (ELO: {self.main_agent_elo:.1f}) playing against K-best opponents: "
                for opponent, count in opponent_summary.items():
                    name_agent = opponent.split("_")[-1]
                    log_message += f"{name_agent}, "
                self.logger.info(log_message)

        total_games_this_iteration = len(opponent_ids)

        # Use single worker to play the games
        worker = SelfPlayWorker(0, self.config, self.device)
        game_data = worker.play_games(
            self.model.state_dict(),
            opponent_state_dicts,
            opponent_ids,
            total_games_this_iteration
        )

        self.total_games_played += len(game_data)
        unique_opponents_count = len(set(oid for oid in opponent_ids if oid is not None))
        return game_data, opponent_elos, unique_opponents_count

    def _process_game_experiences(self, game_data: List[Dict[str, Any]]) -> Tuple[Dict[str, torch.Tensor], int, float, int]:
        """Build current-iteration rollout batch and return metrics."""
        wins_this_iter = 0
        total_reward_this_iter = 0.0
        num_games = len(game_data)
        rollout_experiences: List[Experience] = []

        for game in game_data:
            experiences = game['experiences']

            if experiences['actions'] and game.get('completed_naturally', False):
                if experiences['dones'] and experiences['dones'][-1]:
                    episode_experiences = self.rollout_buffer.build_episode_experiences(
                        card_tensors=experiences['card_tensors'],
                        action_tensors=experiences['action_tensors'],
                        actions=experiences['actions'],
                        rewards=experiences['rewards'],
                        values=experiences['values'],
                        log_probs=experiences['log_probs'],
                        dones=experiences['dones'],
                        chips_placed_player=experiences['chips_placed_player'],
                        chips_placed_opponent=experiences['chips_placed_opponent'],
                        action_masks=experiences['action_masks']
                    )
                    rollout_experiences.extend(episode_experiences)
                    total_reward_this_iter += experiences['rewards'][-1]
                else:
                    self.logger.warning(
                        "Dropping non-terminal main-agent trajectory from rollout batch."
                    )
            elif experiences['actions'] and not game.get('completed_naturally', False):
                self.logger.warning(
                    f"Dropping truncated game after {game.get('steps', 0)} steps from rollout batch."
                )

            # Update ELO ratings based on game result
            self._update_elo_from_game_result(game)

            if game['game_result'] > 0.5:
                wins_this_iter += 1

        average_reward = total_reward_this_iter / num_games if num_games > 0 else 0.0
        rollout_batch = self.rollout_buffer.build_batch(rollout_experiences)
        return rollout_batch, wins_this_iter, average_reward, len(rollout_experiences)

    def _update_elo_from_game_result(self, game: Dict[str, Any]):
        """Update ELO ratings for a single game, attributing the result to the correct opponent."""
        opponent_id = game.get('opponent_id')

        # Skip if no opponent was tracked for this game (pure self-play)
        if opponent_id is None:
            return

        # Determine game result for the main agent
        main_player = game['main_player']
        game_result = game['game_result']

        # Get the correctly calculated chips won from the game data
        main_agent_chips_won = game.get('chips_won', 0.0)

        # Update the main agent's ELO rating against the specific opponent from this game
        self.main_agent_elo = self.agent_pool.update_main_agent_rating(
            self.main_agent_elo,
            opponent_id,  # Use the opponent_id from the game data
            game_result,
            main_agent_chips_won
        )

        # Update main agent's overall statistics
        self.main_agent_games_played += 1
        if game_result > 0.5:  # A win
            self.main_agent_wins += 1

        self.main_agent_chips_won += main_agent_chips_won

    def _update_model(self, rollout_batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Update model using PPO loss with current iteration experience only."""
        self.model.train()

        num_samples = rollout_batch['actions'].shape[0]
        batch_size = self.config['training']['batch_size']
        ppo_epochs = self.config['training'].get('ppo_epochs', 4)
        stats_accumulator = []

        for _ in range(ppo_epochs):
            indices = torch.randperm(num_samples, device=self.device)

            for start in range(0, num_samples, batch_size):
                mb_idx = indices[start:start + batch_size]
                batch = {
                    key: value[mb_idx] if torch.is_tensor(value) else value
                    for key, value in rollout_batch.items()
                }

                policy_logits, values = self.model(
                    batch['card_tensors'],
                    batch['action_tensors'],
                    batch.get('action_masks')
                )

                loss_dict = self.ppo_loss.compute_loss(
                    policy_logits=policy_logits,
                    values=values,
                    actions=batch['actions'],
                    old_log_probs=batch['log_probs'],
                    advantages=batch['advantages'],
                    returns=batch['returns'],
                    chips_placed_player=batch['chips_placed_player'],
                    chips_placed_opponent=batch['chips_placed_opponent'],
                    action_mask=batch.get('action_masks')
                )

                grad_stats = self.ppo_loss.update_parameters(
                    self.model, self.optimizer, loss_dict
                )

                stats_accumulator.append({
                    **{k: v.detach().item() if torch.is_tensor(v) else v for k, v in loss_dict.items()},
                    **grad_stats
                })

        # Step the scheduler after the optimizer
        self.scheduler.step()

        return self._aggregate_training_stats(stats_accumulator)

    def _aggregate_training_stats(self, stats: List[Dict[str, Any]]) -> Dict[str, float]:
        """Average numeric PPO stats across minibatches."""
        if not stats:
            return {}

        aggregated = {}
        keys = set().union(*(item.keys() for item in stats))
        for key in keys:
            values = [
                item[key] for item in stats
                if isinstance(item.get(key), (int, float, np.floating, np.integer))
                and not isinstance(item.get(key), bool)
            ]
            if values:
                aggregated[key] = float(np.mean(values))
        return aggregated

    def _update_agent_pool(self):
        """Add historical snapshot of main agent to pool (Paper Algorithm)."""
        # Calculate main agent's win rate for the just-completed iteration
        main_agent_win_rate = self.main_agent_wins / self.main_agent_games_played if self.main_agent_games_played > 0 else 0.5

        # Get latest training metrics
        performance_metrics = self.metrics_tracker.get_latest_metrics()

        # Add the main agent's final performance stats to be stored with the snapshot
        performance_metrics['win_rate'] = main_agent_win_rate
        performance_metrics['elo_rating'] = self.main_agent_elo
        performance_metrics['games_played'] = self.main_agent_games_played
        performance_metrics['total_chips_won'] = self.main_agent_chips_won

        # Paper: "maintains a pool of competing agents from the historical versions of the main agent"
        self.agent_pool.add_historical_snapshot(
            self.model.state_dict(),
            self.current_iteration,
            performance_metrics
        )

        # Reset main agent's win/loss stats for the next cycle
        self.main_agent_games_played = 0
        self.main_agent_wins = 0
        self.main_agent_chips_won = 0.0

    def _evaluate_and_log(self):
        """Evaluate model and log metrics."""
        # Get pool statistics
        pool_stats = self.agent_pool.get_pool_statistics()

        # Log statistics
        self.logger.info(f"Iteration {self.current_iteration}")
        self.logger.info(f"Games played: {self.total_games_played}")
        self.logger.info(f"Pool size: {pool_stats['pool_size']}")

        if pool_stats['pool_size'] > 0:
            self.logger.info(f"Average ELO: {pool_stats['average_rating']:.1f}")

    def _save_checkpoint(self):
        """Save training checkpoint."""
        checkpoint_path = Path(self.config['paths']['checkpoints_dir']) / f"checkpoint_{self.current_iteration}.pt"

        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'iteration': self.current_iteration,
            'current_iteration': self.current_iteration,
            'total_games_played': self.total_games_played,
            'main_agent_elo': self.main_agent_elo,
            'main_agent_games_played': self.main_agent_games_played,
            'main_agent_wins': self.main_agent_wins,
            'main_agent_chips_won': self.main_agent_chips_won,
            'metrics_tracker': self.metrics_tracker.state_dict(),
            'config': self.config
        }

        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"Saved checkpoint: {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load training checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            target_t_max = self.config['training']['iterations']
            if getattr(self.scheduler, 'T_max', target_t_max) != target_t_max:
                self.scheduler.T_max = target_t_max
                self.logger.info(f"Adjusted scheduler T_max to target iterations: {target_t_max}")
        else:
            self.logger.warning("Checkpoint has no scheduler state; using current scheduler state.")

        self.current_iteration = checkpoint.get('iteration', checkpoint.get('current_iteration', -1))
        self.total_games_played = checkpoint.get('total_games_played', self.total_games_played)
        self.main_agent_elo = checkpoint.get('main_agent_elo', self.main_agent_elo)
        self.main_agent_games_played = checkpoint.get('main_agent_games_played', self.main_agent_games_played)
        self.main_agent_wins = checkpoint.get('main_agent_wins', self.main_agent_wins)
        self.main_agent_chips_won = checkpoint.get('main_agent_chips_won', self.main_agent_chips_won)
        if 'metrics_tracker' in checkpoint:
            self.metrics_tracker.load_state_dict(checkpoint['metrics_tracker'])
        else:
            self.logger.warning("Checkpoint has no metrics tracker state; starting fresh metrics history.")

        self.logger.info(f"Loaded checkpoint from iteration {self.current_iteration}")
