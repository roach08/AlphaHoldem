"""
Agent Pool Management for K-Best Self-Play.

Manages the pool of historical agents for diverse self-play training.
Implements ELO rating system and agent selection strategies.
"""

import torch
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
import random
import copy
from pathlib import Path
import json


@dataclass
class AgentInfo:
    """Information about an agent in the pool."""
    agent_id: str
    model_path: str
    elo_rating: float
    games_played: int
    win_rate: float
    creation_iteration: int
    last_updated: int
    performance_metrics: Dict[str, float]


class ELORatingSystem:
    """ELO rating system for agent evaluation."""
    
    def __init__(self, k_factor: float = 32.0, initial_rating: float = 1500.0):
        self.k_factor = k_factor
        self.initial_rating = initial_rating
    
    def expected_score(self, rating_a: float, rating_b: float) -> float:
        """Calculate expected score for player A against player B."""
        return 1.0 / (1.0 + 10**((rating_b - rating_a) / 400.0))
    
    def update_ratings(self, rating_a: float, rating_b: float, 
                      score_a: float) -> Tuple[float, float]:
        """
        Update ELO ratings based on game result.
        
        Args:
            rating_a: Current rating of player A
            rating_b: Current rating of player B
            score_a: Score for player A (1.0 = win, 0.5 = draw, 0.0 = loss)
            
        Returns:
            Tuple of (new_rating_a, new_rating_b)
        """
        expected_a = self.expected_score(rating_a, rating_b)
        expected_b = self.expected_score(rating_b, rating_a)
        
        new_rating_a = rating_a + self.k_factor * (score_a - expected_a)
        new_rating_b = rating_b + self.k_factor * ((1.0 - score_a) - expected_b)
        
        return new_rating_a, new_rating_b


class AgentPool:
    """
    Agent Pool for K-Best Self-Play (Paper Algorithm).

    Paper: "The proposed algorithm maintains a pool of competing agents
    from the historical versions of the main agent."

    Key Points:
    - ONE main agent that keeps training
    - Pool contains K best HISTORICAL SNAPSHOTS of the main agent
    - Main agent plays against its own historical versions
    - ELO ratings track performance of historical snapshots
    """
    
    def __init__(self,
                 max_pool_size: int = 10,
                 min_games_for_rating: int = 50,
                 save_directory: str = "./agent_pool",
                 elo_k_factor: float = 32.0,
                 initial_rating: float = 1500.0):
        
        self.max_pool_size = max_pool_size
        self.min_games_for_rating = min_games_for_rating
        self.save_directory = Path(save_directory)
        self.save_directory.mkdir(parents=True, exist_ok=True)
        
        # ELO rating system
        self.elo_system = ELORatingSystem(k_factor=elo_k_factor, initial_rating=initial_rating)
        
        # Agent pool
        self.agents: List[AgentInfo] = []
        self.current_main_agent: Optional[AgentInfo] = None
        
        # Statistics
        self.total_games_played = 0
        self.pool_history = []
        
        # Load existing pool if available
        self._load_pool_state()
    
    def add_historical_snapshot(self, model_state_dict: Dict, iteration: int,
                               performance_metrics: Optional[Dict[str, float]] = None) -> str:
        """
        Add historical snapshot of the main agent to the pool.

        Paper: "maintains a pool of competing agents from the historical
        versions of the main agent"

        Args:
            model_state_dict: Main agent's model state at this iteration
            iteration: Training iteration when snapshot was taken
            performance_metrics: Optional performance metrics

        Returns:
            Historical agent ID
        """
        agent_id = f"main_agent_iter_{iteration}"
        model_path = self.save_directory / f"{agent_id}.pt"

        # Save model
        torch.save(model_state_dict, model_path)

        # Create historical snapshot info with proper metrics initialization
        default_metrics = {
            'historical_snapshot': True,
            'total_chips_won': 0.0
        }
        if performance_metrics:
            default_metrics.update(performance_metrics)

        agent_info = AgentInfo(
            agent_id=agent_id,
            model_path=str(model_path),
            elo_rating=performance_metrics.get('elo_rating', self.elo_system.initial_rating),
            games_played=performance_metrics.get('games_played', 0),
            win_rate=performance_metrics.get('win_rate', 0.5),
            creation_iteration=iteration,
            last_updated=iteration,
            performance_metrics=default_metrics
        )

        self.agents.append(agent_info)

        # FIXED: Remove pool size limit to allow indefinite growth
        # Paper specifies maintaining historical snapshots, not capping pool size
        # The pool should grow as training progresses to maintain diversity

        self._save_pool_state()
        return agent_id
    
    def select_opponent(self, exclude_agent_id: Optional[str] = None) -> Optional[AgentInfo]:
        """
        Select opponent agent for self-play.
        
        Uses rating-based selection with some randomness for diversity.
        
        Args:
            exclude_agent_id: Agent ID to exclude from selection
            
        Returns:
            Selected agent info or None if pool is empty
        """
        if not self.agents:
            return None
        
        # Filter available agents
        available_agents = [
            agent for agent in self.agents 
            if agent.agent_id != exclude_agent_id
        ]
        
        if not available_agents:
            return None
        
        # Selection strategy: weighted by ELO rating with exploration
        ratings = np.array([agent.elo_rating for agent in available_agents])
        games_played = np.array([agent.games_played for agent in available_agents])

        # Enhanced bootstrap strategy for early training
        total_games = games_played.sum()

        if total_games < self.min_games_for_rating * len(available_agents):
            # Bootstrap phase: prioritize diversity and exploration
            exploration_bonus = 200.0 / (games_played + 1)  # Stronger exploration
            # Add iteration-based diversity bonus
            iterations = np.array([agent.creation_iteration for agent in available_agents])
            iteration_diversity = (iterations.max() - iterations) * 0.5  # Prefer older agents
            adjusted_ratings = ratings + exploration_bonus + iteration_diversity
            temperature = 300.0  # Higher temperature for more randomness
        else:
            # Mature phase: ELO-based selection with moderate exploration
            exploration_bonus = 100.0 / (games_played + 1)  # Standard exploration
            adjusted_ratings = ratings + exploration_bonus
            temperature = 200.0  # Standard temperature

        # Convert to probabilities (softmax with temperature)
        probabilities = np.exp(adjusted_ratings / temperature)
        probabilities /= probabilities.sum()
        
        # Select agent
        selected_idx = np.random.choice(len(available_agents), p=probabilities)
        selected_agent = available_agents[selected_idx]

        # Optional debug logging (can be enabled for analysis)
        if hasattr(self, '_debug_selection') and self._debug_selection:
            print(f"Agent Selection Debug:")
            for i, agent in enumerate(available_agents):
                prob = probabilities[i]
                selected = "★" if i == selected_idx else " "
                print(f"  {selected} {agent.agent_id}: ELO={agent.elo_rating:.0f}, "
                      f"Games={agent.games_played}, Prob={prob:.3f}")

        return selected_agent
    
    def update_ratings_from_game(self, agent_a_id: str, agent_b_id: str,
                                result: float, chips_won: float = 0.0):
        """
        Update agent ratings based on game result.

        Args:
            agent_a_id: ID of first agent
            agent_b_id: ID of second agent
            result: Result for agent A (1.0 = win, 0.5 = tie, 0.0 = loss)
            chips_won: Chips won by agent A (for additional metrics)
        """
        agent_a = self._get_agent_by_id(agent_a_id)
        agent_b = self._get_agent_by_id(agent_b_id)

        if agent_a is None or agent_b is None:
            return

        # Update ELO ratings
        new_rating_a, new_rating_b = self.elo_system.update_ratings(
            agent_a.elo_rating, agent_b.elo_rating, result
        )

        agent_a.elo_rating = new_rating_a
        agent_b.elo_rating = new_rating_b

        # Update game statistics
        agent_a.games_played += 1
        agent_b.games_played += 1

        # Update win rates (exponential moving average)
        alpha = 0.1  # Learning rate for moving average
        agent_a.win_rate = (1 - alpha) * agent_a.win_rate + alpha * result
        agent_b.win_rate = (1 - alpha) * agent_b.win_rate + alpha * (1.0 - result)

        # Update performance metrics (ensure both agents have the metric)
        if 'total_chips_won' not in agent_a.performance_metrics:
            agent_a.performance_metrics['total_chips_won'] = 0.0
        if 'total_chips_won' not in agent_b.performance_metrics:
            agent_b.performance_metrics['total_chips_won'] = 0.0

        agent_a.performance_metrics['total_chips_won'] += chips_won
        agent_b.performance_metrics['total_chips_won'] -= chips_won

        self.total_games_played += 1
        self._save_pool_state()

    def update_main_agent_rating(self, main_agent_rating: float, opponent_id: str,
                                result: float, chips_won: float = 0.0) -> float:
        """
        Update main agent's ELO rating against a historical opponent.

        Args:
            main_agent_rating: Current ELO rating of main agent
            opponent_id: ID of opponent agent from pool
            result: Result for main agent (1.0 = win, 0.5 = tie, 0.0 = loss)
            chips_won: Chips won by main agent

        Returns:
            New ELO rating for main agent
        """
        opponent = self._get_agent_by_id(opponent_id)
        if opponent is None:
            return main_agent_rating

        # Update ELO ratings
        new_main_rating, new_opponent_rating = self.elo_system.update_ratings(
            main_agent_rating, opponent.elo_rating, result
        )

        # Update opponent's rating and statistics in the pool
        opponent.elo_rating = new_opponent_rating
        opponent.games_played += 1

        # Update opponent's win rate
        alpha = 0.1
        opponent.win_rate = (1 - alpha) * opponent.win_rate + alpha * (1.0 - result)

        # Update opponent's performance metrics
        if 'total_chips_won' not in opponent.performance_metrics:
            opponent.performance_metrics['total_chips_won'] = 0.0
        opponent.performance_metrics['total_chips_won'] -= chips_won

        self.total_games_played += 1
        self._save_pool_state()

        return new_main_rating
    
    def get_pool_statistics(self) -> Dict[str, Any]:
        """Get statistics about the agent pool."""
        if not self.agents:
            return {
                'pool_size': 0,
                'total_games': self.total_games_played,
                'average_rating': 0.0,
                'rating_std': 0.0
            }
        
        ratings = [agent.elo_rating for agent in self.agents]
        games_played = [agent.games_played for agent in self.agents]
        win_rates = [agent.win_rate for agent in self.agents]
        
        return {
            'pool_size': len(self.agents),
            'total_games': self.total_games_played,
            'average_rating': np.mean(ratings),
            'rating_std': np.std(ratings),
            'max_rating': np.max(ratings),
            'min_rating': np.min(ratings),
            'average_games_played': np.mean(games_played),
            'average_win_rate': np.mean(win_rates),
            'agents': [
                {
                    'id': agent.agent_id,
                    'rating': agent.elo_rating,
                    'games': agent.games_played,
                    'win_rate': agent.win_rate,
                    'iteration': agent.creation_iteration
                }
                for agent in sorted(self.agents, key=lambda x: x.elo_rating, reverse=True)
            ]
        }
    
    def get_best_agents(self, k: int = 5) -> List[AgentInfo]:
        """Get top K agents by ELO rating for K-Best Self-Play."""
        sorted_agents = sorted(self.agents, key=lambda x: x.elo_rating, reverse=True)
        return sorted_agents[:k]

    def select_k_best_opponent(self, k: int = None, exclude_agent_id: Optional[str] = None) -> Optional[AgentInfo]:
        """
        Select opponent from K best agents (Paper: K-Best Self-Play).

        This implements the paper's K-Best Self-Play algorithm:
        1. Keep only K best agents by ELO rating
        2. Select opponent uniformly from these K agents
        3. Ensures training against diverse strong opponents

        Args:
            k: Number of best agents to consider (default: max_pool_size)
            exclude_agent_id: Agent ID to exclude from selection

        Returns:
            Selected agent from K best, or None if pool is empty
        """
        if not self.agents:
            return None

        if k is None:
            k = self.max_pool_size

        # Get K best agents
        k_best = self.get_best_agents(k)

        # Filter out excluded agent
        available_agents = [
            agent for agent in k_best
            if agent.agent_id != exclude_agent_id
        ]

        if not available_agents:
            return None

        # Paper: Select uniformly from K best agents
        # This ensures training against the strongest historical versions
        selected_agent = np.random.choice(available_agents)

        return selected_agent
    
    def load_agent_model(self, agent_id: str, device: str = 'cpu') -> Optional[Dict]:
        """Load agent model state dict."""
        agent = self._get_agent_by_id(agent_id)
        if agent is None:
            return None
        
        try:
            return torch.load(agent.model_path, map_location=device)
        except Exception as e:
            print(f"Error loading agent {agent_id}: {e}")
            return None
    
    def _get_agent_by_id(self, agent_id: str) -> Optional[AgentInfo]:
        """Get agent by ID."""
        for agent in self.agents:
            if agent.agent_id == agent_id:
                return agent
        return None
    
    def _remove_weakest_agent(self):
        """Remove the weakest agent from the pool."""
        if not self.agents:
            return
        
        # Find agent with lowest rating that has played enough games
        eligible_agents = [
            agent for agent in self.agents 
            if agent.games_played >= self.min_games_for_rating
        ]
        
        if not eligible_agents:
            # If no agent has played enough games, remove oldest
            oldest_agent = min(self.agents, key=lambda x: x.creation_iteration)
            self.agents.remove(oldest_agent)
        else:
            # Remove lowest rated agent
            weakest_agent = min(eligible_agents, key=lambda x: x.elo_rating)
            self.agents.remove(weakest_agent)
            
            # Clean up model file
            try:
                Path(weakest_agent.model_path).unlink()
            except Exception:
                pass

    def _remove_weakest_agent_k_best(self):
        """
        Remove weakest agent to maintain K-Best pool (Paper Algorithm).

        Paper: "The proposed algorithm maintains a pool of competing agents
        from the historical versions of the main agent. Then, by competing
        among different agents, the algorithm selects the K best survivors
        from their ELO scores."
        """
        if not self.agents:
            return

        # Sort agents by ELO rating (descending)
        sorted_agents = sorted(self.agents, key=lambda x: x.elo_rating, reverse=True)

        # Keep only the K best agents
        agents_to_keep = sorted_agents[:self.max_pool_size]
        agents_to_remove = sorted_agents[self.max_pool_size:]

        # Remove weakest agents and their model files
        for agent in agents_to_remove:
            self.agents.remove(agent)
            if agent.model_path:
                try:
                    Path(agent.model_path).unlink()
                except Exception:
                    pass

    def _save_pool_state(self):
        """Save pool state to disk."""
        state = {
            'agents': [
                {
                    'agent_id': agent.agent_id,
                    'model_path': agent.model_path,
                    'elo_rating': agent.elo_rating,
                    'games_played': agent.games_played,
                    'win_rate': agent.win_rate,
                    'creation_iteration': agent.creation_iteration,
                    'last_updated': agent.last_updated,
                    'performance_metrics': agent.performance_metrics
                }
                for agent in self.agents
            ],
            'total_games_played': self.total_games_played,
            'max_pool_size': self.max_pool_size
        }
        
        with open(self.save_directory / 'pool_state.json', 'w') as f:
            json.dump(state, f, indent=2)
    
    def _load_pool_state(self):
        """Load pool state from disk."""
        state_file = self.save_directory / 'pool_state.json'
        if not state_file.exists():
            return
        
        try:
            with open(state_file, 'r') as f:
                state = json.load(f)
            
            self.agents = [
                AgentInfo(**agent_data) for agent_data in state['agents']
            ]
            self.total_games_played = state.get('total_games_played', 0)
            
        except Exception as e:
            print(f"Error loading pool state: {e}")
            self.agents = []
