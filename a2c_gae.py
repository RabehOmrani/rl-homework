"""
A2C (Advantage Actor-Critic) with GAE Implementation - FIXED
Uses Generalized Advantage Estimation for better advantage computation.
Implements shared network architecture with GAE.
Fixed numerical stability and file handling issues.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gymnasium as gym
from collections import deque
import os
import json
from pathlib import Path
import tempfile
import shutil
from utils import (
    SharedNetwork, device,
    compute_gae, normalize_advantages,
    plot_rewards, save_checkpoint, load_checkpoint, save_metrics
)

torch.backends.cudnn.benchmark = True
class A2CGAE:
    """
    A2C algorithm with Generalized Advantage Estimation (GAE).
    Uses shared network architecture with GAE for variance reduction.
    """
    def __init__(self, 
                 env_name: str,
                 lr: float = 3e-4,  # Reduced for stability
                 gamma: float = 0.99,
                 lambda_gae: float = 0.95,
                 entropy_coef: float = 0.01,
                 value_loss_coef: float = 0.5,
                 n_steps: int = 16,
                 hidden_dim: int = 128,
                 use_cnn: bool = False,
                 seed: int = 0):
        """
        Initialize A2C agent with GAE.
        
        Args:
            env_name: Gymnasium environment name
            lr: Learning rate for shared network
            gamma: Discount factor
            lambda_gae: GAE lambda parameter (bias-variance tradeoff)
            entropy_coef: Entropy regularization coefficient
            value_loss_coef: Value loss coefficient
            n_steps: Number of steps for rollout
            hidden_dim: Hidden dimension for networks
            use_cnn: Whether to use CNN architecture (for images)
            seed: Random seed
        """
        self.env_name = env_name
        self.gamma = gamma
        self.lambda_gae = lambda_gae
        self.entropy_coef = entropy_coef
        self.value_loss_coef = value_loss_coef
        self.n_steps = n_steps
        self.seed = seed
        
        # Set random seeds
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # Create environment
        self.env = gym.make(env_name)
        self.env.action_space.seed(seed)
        
        # Get observation and action dimensions
        if use_cnn:
            # For image observations (Atari)
            self.obs_shape = (4, 84, 84)  # 4 stacked frames
        else:
            self.obs_shape = self.env.observation_space.shape
        
        self.action_dim = self.env.action_space.n
        
        # Initialize shared network
        self.network = SharedNetwork(
            self.obs_shape, 
            self.action_dim, 
            hidden_dim=hidden_dim,
            use_cnn=use_cnn
        ).to(device)
        
        # Single optimizer for shared network with lower learning rate
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        
        # Rollout storage
        self.rollout_states = []
        self.rollout_actions = []
        self.rollout_rewards = []
        self.rollout_dones = []
        self.rollout_values = []
        
        # Frame stacking for Atari
        self.use_cnn = use_cnn
        if use_cnn:
            self.frame_stack = deque(maxlen=4)
    
    def get_stacked_frames(self, frame):
        """Stack frames for Atari."""
        from utils import preprocess_atari_frame
        processed = preprocess_atari_frame(frame)
        
        # Initialize stack with same frame if empty
        if len(self.frame_stack) == 0:
            for _ in range(4):
                self.frame_stack.append(processed)
        else:
            self.frame_stack.append(processed)
        
        return np.array(self.frame_stack, dtype=np.float32)
    
    def select_action(self, state):
        """Select action and get value estimate."""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        
        # Check for NaN in input
        if torch.isnan(state_tensor).any():
            print("WARNING: NaN detected in state")
            state_tensor = torch.nan_to_num(state_tensor, 0.0)
        
        with torch.no_grad():
            probs = self.network.get_action_probs(state_tensor)
            value = self.network.get_value(state_tensor)
            
            # Check for NaN in outputs
            if torch.isnan(probs).any() or torch.isnan(value).any():
                print("WARNING: NaN detected in network outputs")
                # Return random action and zero value
                return np.random.randint(0, self.action_dim), 0.0
            
            # Ensure probs are valid
            if (probs <= 0).any() or probs.sum() == 0:
                print("WARNING: Invalid probabilities, using uniform distribution")
                probs = torch.ones_like(probs) / probs.shape[-1]
            
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
        
        return action.item(), value.item()
    
    def store_transition(self, state, action, reward, done, value):
        """Store transition data in rollout buffer."""
        # Validate data before storing
        if np.isnan(reward) or np.isinf(reward):
            print(f"WARNING: Invalid reward {reward}, clipping")
            reward = np.clip(reward, -100, 100)
        
        if np.isnan(value) or np.isinf(value):
            print(f"WARNING: Invalid value {value}, setting to 0")
            value = 0.0
        
        self.rollout_states.append(state)
        self.rollout_actions.append(action)
        self.rollout_rewards.append(reward)
        self.rollout_dones.append(float(done))
        self.rollout_values.append(value)
    
    def update(self, next_state, done):
        """
        Update network using GAE for advantage computation.
        
        Args:
            next_state: Next state after rollout
            done: Whether episode is done
        """
        # Bootstrap value for next state if not done
        if done:
            next_value = 0.0
        else:
            with torch.no_grad():
                next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(device)
                if torch.isnan(next_state_tensor).any():
                    next_state_tensor = torch.nan_to_num(next_state_tensor, 0.0)
                next_value_tensor = self.network.get_value(next_state_tensor)
                if torch.isnan(next_value_tensor).any():
                    next_value = 0.0
                else:
                    next_value = next_value_tensor.item()
        
        # Add next_value to value list for GAE computation
        values_with_next = np.array(self.rollout_values + [next_value], dtype=np.float32)
        rewards = np.array(self.rollout_rewards, dtype=np.float32)
        dones = np.array(self.rollout_dones, dtype=np.float32)
        
        # Check for invalid values
        if np.any(np.isnan(rewards)) or np.any(np.isinf(rewards)):
            print("WARNING: Invalid rewards detected, skipping update")
            self._clear_rollout()
            return 0.0, 0.0, 0.0
        
        if np.any(np.isnan(values_with_next)) or np.any(np.isinf(values_with_next)):
            print("WARNING: Invalid values detected, skipping update")
            self._clear_rollout()
            return 0.0, 0.0, 0.0
        
        # Compute GAE advantages
        try:
            advantages = compute_gae(
                rewards=rewards,
                values=values_with_next[:-1],  # Remove next_value for GAE
                dones=dones,
                gamma=self.gamma,
                lambda_=self.lambda_gae
            )
        except Exception as e:
            print(f"WARNING: GAE computation failed: {e}")
            self._clear_rollout()
            return 0.0, 0.0, 0.0
        
        # Check for invalid advantages
        if np.any(np.isnan(advantages)) or np.any(np.isinf(advantages)):
            print("WARNING: Invalid advantages computed, skipping update")
            self._clear_rollout()
            return 0.0, 0.0, 0.0
        
        # Normalize advantages with better numerical stability
        try:
            advantages = normalize_advantages(advantages)
        except Exception as e:
            print(f"WARNING: Advantage normalization failed: {e}")
            # Manual normalization with safety
            if len(advantages) > 1:
                adv_mean = np.mean(advantages)
                adv_std = np.std(advantages)
                if adv_std > 1e-8:
                    advantages = (advantages - adv_mean) / (adv_std + 1e-8)
        
        # Compute returns (advantages + values)
        returns = advantages + values_with_next[:-1]
        
        # Clip returns to prevent extreme values
        returns = np.clip(returns, -1000, 1000)
        
        # Convert rollout data to tensors
        states = torch.FloatTensor(np.array(self.rollout_states)).to(device)
        actions = torch.LongTensor(self.rollout_actions).to(device)
        advantages_tensor = torch.FloatTensor(advantages).to(device)
        returns_tensor = torch.FloatTensor(returns).to(device)
        
        # Check for NaN in tensors
        if torch.isnan(states).any() or torch.isnan(advantages_tensor).any() or torch.isnan(returns_tensor).any():
            print("WARNING: NaN in tensors, skipping update")
            self._clear_rollout()
            return 0.0, 0.0, 0.0
        
        # Forward pass through shared network
        try:
            logits, values = self.network(states)
        except Exception as e:
            print(f"WARNING: Forward pass failed: {e}")
            self._clear_rollout()
            return 0.0, 0.0, 0.0
        
        # Check for NaN in network outputs
        if torch.isnan(logits).any() or torch.isnan(values).any():
            print("WARNING: NaN in network outputs, skipping update")
            self._clear_rollout()
            return 0.0, 0.0, 0.0
        
        # Get action probabilities and distribution
        probs = torch.softmax(logits, dim=-1)
        
        # Check for invalid probabilities
        if torch.isnan(probs).any() or (probs <= 0).any():
            print("WARNING: Invalid probabilities, skipping update")
            self._clear_rollout()
            return 0.0, 0.0, 0.0
        
        dist = torch.distributions.Categorical(probs)
        
        # Get log probabilities for taken actions
        log_probs = dist.log_prob(actions)
        
        # Get entropy
        entropy = dist.entropy()
        
        # Check for NaN
        if torch.isnan(log_probs).any() or torch.isnan(entropy).any():
            print("WARNING: NaN in log_probs or entropy, skipping update")
            self._clear_rollout()
            return 0.0, 0.0, 0.0
        
        # Policy loss (negative for gradient ascent)
        policy_loss = -(log_probs * advantages_tensor.detach()).mean()
        
        # Value loss (MSE between predicted values and returns)
        value_loss = nn.MSELoss()(values.squeeze(), returns_tensor)
        
        # Entropy loss (for exploration)
        entropy_loss = -entropy.mean()
        
        # Check for NaN in losses
        if torch.isnan(policy_loss) or torch.isnan(value_loss) or torch.isnan(entropy_loss):
            print("WARNING: NaN in losses, skipping update")
            self._clear_rollout()
            return 0.0, 0.0, 0.0
        
        # Combined loss
        total_loss = (policy_loss + 
                     self.value_loss_coef * value_loss + 
                     self.entropy_coef * entropy_loss)
        
        if torch.isnan(total_loss):
            print("WARNING: NaN in total loss, skipping update")
            self._clear_rollout()
            return 0.0, 0.0, 0.0
        
        # Update shared network
        self.optimizer.zero_grad()
        total_loss.backward()
        
        # Check for NaN in gradients
        has_nan_grad = False
        for param in self.network.parameters():
            if param.grad is not None and torch.isnan(param.grad).any():
                has_nan_grad = True
                break
        
        if has_nan_grad:
            print("WARNING: NaN in gradients, skipping optimizer step")
            self._clear_rollout()
            return 0.0, 0.0, 0.0
        
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
        self.optimizer.step()
        
        # Clear rollout buffer
        self._clear_rollout()
        
        return policy_loss.item(), value_loss.item(), entropy_loss.item()
    
    def _clear_rollout(self):
        """Clear rollout buffer."""
        self.rollout_states = []
        self.rollout_actions = []
        self.rollout_rewards = []
        self.rollout_dones = []
        self.rollout_values = []
    
    def train(self, num_episodes: int, save_dir: str = "checkpoints", 
              checkpoint_interval: int = 100, resume: bool = True):
        """
        Train the agent.
        
        Args:
            num_episodes: Number of episodes to train
            save_dir: Directory to save checkpoints
            checkpoint_interval: Save checkpoint every N episodes
            resume: Whether to resume from checkpoint if exists
        
        Returns:
            List of episode rewards
        """
        # Create save directory with proper handling
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint_path = save_dir / f"a2c_gae_{self.env_name}_seed{self.seed}.pt"
        
        # Try to resume from checkpoint
        start_episode = 0
        all_rewards = []
        
        if resume and checkpoint_path.exists():
            try:
                checkpoint = torch.load(checkpoint_path, map_location=device)
                self.network.load_state_dict(checkpoint['model_state_dict'])
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                start_episode = checkpoint['episode']
                all_rewards = checkpoint['rewards']
                print(f"Resuming from episode {start_episode}")
            except Exception as e:
                print(f"Failed to load checkpoint: {e}")
                print("Starting from scratch")
                start_episode = 0
                all_rewards = []
        
        for episode in range(start_episode, num_episodes):
            state, info = self.env.reset(seed=self.seed + episode)
            
            # Reset frame stack for Atari
            if self.use_cnn:
                self.frame_stack.clear()
                state = self.get_stacked_frames(state)
            
            episode_reward = 0
            done = False
            truncated = False
            step_count = 0
            
            while not (done or truncated):
                # Collect n-step rollout
                for _ in range(self.n_steps):
                    # Select action and get value
                    action, value = self.select_action(state)
                    
                    # Take action in environment
                    next_state, reward, done, truncated, info = self.env.step(action)
                    
                    if self.use_cnn:
                        next_state = self.get_stacked_frames(next_state)
                    
                    # Store transition
                    self.store_transition(state, action, reward, done, value)
                    
                    episode_reward += reward
                    state = next_state
                    step_count += 1
                    
                    if done or truncated:
                        break
                
                # Update network using GAE
                policy_loss, value_loss, entropy_loss = self.update(state, done or truncated)
                
                if done or truncated:
                    break
            
            # Record reward
            all_rewards.append(episode_reward)
            
            # Logging
            if (episode + 1) % 10 == 0:
                avg_reward = np.mean(all_rewards[-100:]) if len(all_rewards) >= 100 else np.mean(all_rewards)
                print(f"Episode {episode + 1}/{num_episodes} | "
                      f"Reward: {episode_reward:.2f} | "
                      f"Avg(100): {avg_reward:.2f} | "
                      f"Policy Loss: {policy_loss:.4f} | "
                      f"Value Loss: {value_loss:.4f}")
            
            # Save checkpoint with atomic write
            if (episode + 1) % checkpoint_interval == 0:
                try:
                    checkpoint = {
                        'episode': episode + 1,
                        'model_state_dict': self.network.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'rewards': all_rewards
                    }
                    
                    # Use temporary file for atomic write
                    with tempfile.NamedTemporaryFile(
                        mode='wb', 
                        delete=False, 
                        dir=save_dir,
                        suffix='.tmp'
                    ) as tmp_file:
                        torch.save(checkpoint, tmp_file.name)
                        tmp_path = Path(tmp_file.name)
                    
                    # Atomic move
                    shutil.move(str(tmp_path), str(checkpoint_path))
                    
                except Exception as e:
                    print(f"WARNING: Failed to save checkpoint: {e}")
        
        self.env.close()
        return all_rewards


def main(env_name: str, num_episodes: int, seeds: list, 
         save_dir: str = "results", use_cnn: bool = False):
    """
    Main training function for A2C with GAE across multiple seeds.
    
    Args:
        env_name: Gymnasium environment name
        num_episodes: Number of episodes per seed
        seeds: List of random seeds
        save_dir: Directory to save results
        use_cnn: Whether to use CNN (for Atari)
    """
    # Create save directory with proper handling
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    all_rewards = {}
    
    for seed in seeds:
        print(f"\n{'='*60}")
        print(f"Training A2C with GAE on {env_name} with seed {seed}")
        print(f"{'='*60}\n")
        
        agent = A2CGAE(
            env_name=env_name,
            lr=3e-4,  # Reduced for stability
            gamma=0.99,
            lambda_gae=0.95,
            entropy_coef=0.01,
            value_loss_coef=0.5,
            n_steps=16,
            hidden_dim=128,
            use_cnn=use_cnn,
            seed=seed
        )
        
        rewards = agent.train(
            num_episodes=num_episodes,
            save_dir=str(save_dir / "checkpoints"),
            checkpoint_interval=100,
            resume=True
        )
        
        all_rewards[seed] = rewards
        
        # Save individual seed results with atomic write
        try:
            rewards_path = save_dir / f"a2c_gae_{env_name}_seed{seed}_rewards.npy"
            with tempfile.NamedTemporaryFile(
                mode='wb', 
                delete=False, 
                dir=save_dir,
                suffix='.tmp'
            ) as tmp_file:
                np.save(tmp_file.name, rewards)
                tmp_path = Path(tmp_file.name)
            shutil.move(str(tmp_path), str(rewards_path))
        except Exception as e:
            print(f"WARNING: Failed to save rewards for seed {seed}: {e}")
    
    # Plot results
    try:
        plot_path = str(save_dir / f"a2c_gae_{env_name}_training.png")
        plot_rewards(
            all_rewards,
            plot_path,
            title=f"A2C with GAE on {env_name}",
            window=100
        )
    except Exception as e:
        print(f"WARNING: Failed to generate plot: {e}")
    
    # Compute and save statistics
    all_rewards_list = [all_rewards[seed] for seed in seeds]
    mean_final_rewards = [np.mean(rewards[-100:]) if len(rewards) >= 100 else np.mean(rewards) 
                          for rewards in all_rewards_list]
    
    metrics = {
        'algorithm': 'A2C_GAE',
        'environment': env_name,
        'seeds': seeds,
        'num_episodes': num_episodes,
        'mean_final_reward': float(np.mean(mean_final_rewards)),
        'std_final_reward': float(np.std(mean_final_rewards)),
        'all_seeds_final_rewards': [float(x) for x in mean_final_rewards]
    }
    
    # Save metrics with atomic write
    try:
        metrics_path = save_dir / f"a2c_gae_{env_name}_metrics.json"
        with tempfile.NamedTemporaryFile(
            mode='w', 
            delete=False, 
            dir=save_dir,
            suffix='.tmp'
        ) as tmp_file:
            json.dump(metrics, tmp_file, indent=4)
            tmp_path = Path(tmp_file.name)
        shutil.move(str(tmp_path), str(metrics_path))
    except Exception as e:
        print(f"WARNING: Failed to save metrics: {e}")
    
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Mean final reward (last 100 eps): {metrics['mean_final_reward']:.2f} ± {metrics['std_final_reward']:.2f}")
    print(f"Results saved to {save_dir}")
    print(f"{'='*60}\n")
    
    return all_rewards, metrics


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description='Train A2C with GAE agent')
    parser.add_argument('--env', type=str, default='Acrobot-v1',
                       help='Environment name')
    parser.add_argument('--episodes', type=int, default=1000,
                       help='Number of episodes')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4],
                       help='Random seeds')
    parser.add_argument('--save-dir', type=str, default='results/a2c_gae',
                       help='Save directory')
    parser.add_argument('--use-cnn', action='store_true',
                       help='Use CNN architecture (for Atari)')
    
    args = parser.parse_args()
    
    main(args.env, args.episodes, args.seeds, args.save_dir, args.use_cnn)