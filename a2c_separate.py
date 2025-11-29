"""
A2C (Advantage Actor-Critic) with Separate Networks Implementation - FIXED
Uses separate policy and value networks with n-step returns.
Fixed numerical stability issues.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gymnasium as gym
from collections import deque
import os
from utils import (
    PolicyNetwork, ValueNetwork, device,
    compute_advantages, plot_rewards,
    save_checkpoint, load_checkpoint, save_metrics
)

torch.backends.cudnn.benchmark = True
class A2CSeparate:
    """
    A2C algorithm with separate actor and critic networks.
    Uses n-step rollouts without GAE.
    """
    def __init__(self, 
                 env_name: str,
                 lr_policy: float = 3e-4,  # Reduced for stability
                 lr_value: float = 1e-3,
                 gamma: float = 0.99,
                 entropy_coef: float = 0.01,
                 value_loss_coef: float = 0.5,
                 n_steps: int = 16,
                 hidden_dim: int = 128,
                 use_cnn: bool = False,
                 seed: int = 0):
        """
        Initialize A2C agent with separate networks.
        
        Args:
            env_name: Gymnasium environment name
            lr_policy: Learning rate for policy network
            lr_value: Learning rate for value network
            gamma: Discount factor
            entropy_coef: Entropy regularization coefficient
            value_loss_coef: Value loss coefficient
            n_steps: Number of steps for rollout
            hidden_dim: Hidden dimension for networks
            use_cnn: Whether to use CNN architecture (for images)
            seed: Random seed
        """
        self.env_name = env_name
        self.gamma = gamma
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
        
        # Initialize separate policy and value networks
        self.policy = PolicyNetwork(
            self.obs_shape, 
            self.action_dim, 
            hidden_dim=hidden_dim,
            use_cnn=use_cnn
        ).to(device)
        
        self.value_net = ValueNetwork(
            self.obs_shape,
            hidden_dim=hidden_dim,
            use_cnn=use_cnn
        ).to(device)
        
        # Separate optimizers with lower learning rate for policy
        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=lr_policy)
        self.value_optimizer = optim.Adam(self.value_net.parameters(), lr=lr_value)
        
        # Rollout storage
        self.rollout_states = []
        self.rollout_actions = []
        self.rollout_rewards = []
        self.rollout_dones = []
        self.rollout_log_probs = []
        self.rollout_values = []
        self.rollout_entropies = []
        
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
        """Select action using current policy and get value estimate."""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        
        # Check for NaN in input
        if torch.isnan(state_tensor).any():
            print("WARNING: NaN detected in state")
            state_tensor = torch.nan_to_num(state_tensor, 0.0)
        
        with torch.no_grad():
            action = self.policy.get_action(state_tensor)
            value = self.value_net(state_tensor)
            
            # Check for NaN in outputs
            if torch.isnan(value).any():
                print("WARNING: NaN detected in value estimate")
                value = torch.zeros_like(value)
        
        # Get log prob and entropy for training (with gradients)
        log_prob = self.policy.get_log_prob(state_tensor, action)
        entropy = self.policy.get_entropy(state_tensor)
        
        # Check for NaN
        if torch.isnan(log_prob).any() or torch.isnan(entropy).any():
            print("WARNING: NaN detected in log_prob or entropy")
            log_prob = torch.zeros_like(log_prob)
            entropy = torch.zeros_like(entropy)
        
        return action.item(), log_prob, value.item(), entropy
    
    def store_transition(self, state, action, reward, done, log_prob, value, entropy):
        """Store transition data in rollout buffer."""
        self.rollout_states.append(state)
        self.rollout_actions.append(action)
        self.rollout_rewards.append(reward)
        self.rollout_dones.append(done)
        self.rollout_log_probs.append(log_prob)
        self.rollout_values.append(value)
        self.rollout_entropies.append(entropy)
    
    def update(self, next_state, done):
        """
        Update policy and value networks using collected rollout.
        
        Args:
            next_state: Next state after rollout
            done: Whether episode is done
        """
        # Bootstrap value for next state if not done
        if done:
            next_value = 0
        else:
            with torch.no_grad():
                next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(device)
                if torch.isnan(next_state_tensor).any():
                    next_state_tensor = torch.nan_to_num(next_state_tensor, 0.0)
                next_value = self.value_net(next_state_tensor).item()
                if np.isnan(next_value):
                    next_value = 0.0
        
        # Compute n-step returns
        returns = []
        R = next_value
        for reward, done_flag in zip(reversed(self.rollout_rewards), reversed(self.rollout_dones)):
            R = reward + self.gamma * R * (1 - done_flag)
            returns.insert(0, R)
        
        returns = np.array(returns, dtype=np.float32)
        
        # Check for invalid returns
        if np.any(np.isnan(returns)) or np.any(np.isinf(returns)):
            print("WARNING: Invalid returns detected, skipping update")
            self._clear_rollout()
            return 0.0, 0.0, 0.0
        
        # Convert rollout data to tensors
        states = torch.FloatTensor(np.array(self.rollout_states)).to(device)
        actions = torch.LongTensor(self.rollout_actions).to(device)
        log_probs = torch.stack(self.rollout_log_probs)
        old_values = torch.FloatTensor(self.rollout_values).to(device)
        entropies = torch.stack(self.rollout_entropies)
        returns_tensor = torch.FloatTensor(returns).to(device)
        
        # Compute advantages using old values (detached for policy update)
        advantages = returns_tensor - old_values.detach()
        
        # Normalize advantages with better numerical stability
        if len(advantages) > 1:
            adv_mean = advantages.mean()
            adv_std = advantages.std()
            if adv_std > 1e-8:  # Only normalize if std is meaningful
                advantages = (advantages - adv_mean) / (adv_std + 1e-8)
        
        # Check for NaN in advantages
        if torch.isnan(advantages).any():
            print("WARNING: NaN in advantages, skipping update")
            self._clear_rollout()
            return 0.0, 0.0, 0.0
        
        # Policy loss
        policy_loss = -(log_probs.squeeze() * advantages.detach()).mean()
        
        # Entropy loss (for exploration)
        entropy_loss = -entropies.mean()
        
        # Update policy network
        self.policy_optimizer.zero_grad()
        policy_loss_total = policy_loss + self.entropy_coef * entropy_loss
        
        # Check for NaN in loss
        if torch.isnan(policy_loss_total):
            print("WARNING: NaN in policy loss, skipping update")
            self._clear_rollout()
            return 0.0, 0.0, 0.0
        
        policy_loss_total.backward()
        
        # Clip gradients more aggressively
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
        
        # Check for NaN in gradients
        has_nan_grad = False
        for param in self.policy.parameters():
            if param.grad is not None and torch.isnan(param.grad).any():
                has_nan_grad = True
                break
        
        if not has_nan_grad:
            self.policy_optimizer.step()
        else:
            print("WARNING: NaN in policy gradients, skipping optimizer step")
        
        # Compute value loss with fresh forward pass
        current_values = self.value_net(states)
        value_loss = nn.MSELoss()(current_values.squeeze(), returns_tensor)
        
        # Update value network
        self.value_optimizer.zero_grad()
        
        if not torch.isnan(value_loss):
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), 0.5)
            
            # Check for NaN in value gradients
            has_nan_grad = False
            for param in self.value_net.parameters():
                if param.grad is not None and torch.isnan(param.grad).any():
                    has_nan_grad = True
                    break
            
            if not has_nan_grad:
                self.value_optimizer.step()
            else:
                print("WARNING: NaN in value gradients, skipping optimizer step")
        else:
            print("WARNING: NaN in value loss, skipping update")
        
        # Clear rollout buffer
        self._clear_rollout()
        
        return (
            policy_loss.item() if not torch.isnan(policy_loss) else 0.0,
            value_loss.item() if not torch.isnan(value_loss) else 0.0,
            entropy_loss.item() if not torch.isnan(entropy_loss) else 0.0
        )
    
    def _clear_rollout(self):
        """Clear rollout buffer."""
        self.rollout_states = []
        self.rollout_actions = []
        self.rollout_rewards = []
        self.rollout_dones = []
        self.rollout_log_probs = []
        self.rollout_values = []
        self.rollout_entropies = []
    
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
        os.makedirs(save_dir, exist_ok=True)
        checkpoint_path = os.path.join(save_dir, f"a2c_separate_{self.env_name}_seed{self.seed}.pt")
        
        # Try to resume from checkpoint
        start_episode = 0
        all_rewards = []
        
        if resume and os.path.exists(checkpoint_path):
            try:
                checkpoint = torch.load(checkpoint_path, map_location=device)
                self.policy.load_state_dict(checkpoint['policy_state_dict'])
                self.value_net.load_state_dict(checkpoint['value_state_dict'])
                self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer_state_dict'])
                self.value_optimizer.load_state_dict(checkpoint['value_optimizer_state_dict'])
                start_episode = checkpoint['episode']
                all_rewards = checkpoint['rewards']
                print(f"Resuming from episode {start_episode}")
            except Exception as e:
                print(f"Failed to load checkpoint: {e}")
                print("Starting from scratch")
        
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
                    # Select action
                    action, log_prob, value, entropy = self.select_action(state)
                    
                    # Take action in environment
                    next_state, reward, done, truncated, info = self.env.step(action)
                    
                    if self.use_cnn:
                        next_state = self.get_stacked_frames(next_state)
                    
                    # Store transition
                    self.store_transition(state, action, reward, done, log_prob, value, entropy)
                    
                    episode_reward += reward
                    state = next_state
                    step_count += 1
                    
                    if done or truncated:
                        break
                
                # Update networks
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
            
            # Save checkpoint
            if (episode + 1) % checkpoint_interval == 0:
                checkpoint = {
                    'episode': episode + 1,
                    'policy_state_dict': self.policy.state_dict(),
                    'value_state_dict': self.value_net.state_dict(),
                    'policy_optimizer_state_dict': self.policy_optimizer.state_dict(),
                    'value_optimizer_state_dict': self.value_optimizer.state_dict(),
                    'rewards': all_rewards
                }
                torch.save(checkpoint, checkpoint_path)
        
        self.env.close()
        return all_rewards


def main(env_name: str, num_episodes: int, seeds: list, 
         save_dir: str = "results", use_cnn: bool = False):
    """
    Main training function for A2C (separate networks) across multiple seeds.
    
    Args:
        env_name: Gymnasium environment name
        num_episodes: Number of episodes per seed
        seeds: List of random seeds
        save_dir: Directory to save results
        use_cnn: Whether to use CNN (for Atari)
    """
    os.makedirs(save_dir, exist_ok=True)
    
    all_rewards = {}
    
    for seed in seeds:
        print(f"\n{'='*60}")
        print(f"Training A2C (Separate) on {env_name} with seed {seed}")
        print(f"{'='*60}\n")
        
        agent = A2CSeparate(
            env_name=env_name,
            lr_policy=3e-4,  # Reduced for stability
            lr_value=1e-3,
            gamma=0.99,
            entropy_coef=0.01,
            value_loss_coef=0.5,
            n_steps=16,
            hidden_dim=128,
            use_cnn=use_cnn,
            seed=seed
        )
        
        rewards = agent.train(
            num_episodes=num_episodes,
            save_dir=os.path.join(save_dir, "checkpoints"),
            checkpoint_interval=100,
            resume=True
        )
        
        all_rewards[seed] = rewards
        
        # Save individual seed results
        np.save(
            os.path.join(save_dir, f"a2c_separate_{env_name}_seed{seed}_rewards.npy"),
            rewards
        )
    
    # Plot results
    plot_path = os.path.join(save_dir, f"a2c_separate_{env_name}_training.png")
    plot_rewards(
        all_rewards,
        plot_path,
        title=f"A2C (Separate Networks) on {env_name}",
        window=100
    )
    
    # Compute and save statistics
    all_rewards_list = [all_rewards[seed] for seed in seeds]
    mean_final_rewards = [np.mean(rewards[-100:]) for rewards in all_rewards_list]
    
    metrics = {
        'algorithm': 'A2C_Separate',
        'environment': env_name,
        'seeds': seeds,
        'num_episodes': num_episodes,
        'mean_final_reward': float(np.mean(mean_final_rewards)),
        'std_final_reward': float(np.std(mean_final_rewards)),
        'all_seeds_final_rewards': [float(x) for x in mean_final_rewards]
    }
    
    save_metrics(metrics, os.path.join(save_dir, f"a2c_separate_{env_name}_metrics.json"))
    
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Mean final reward (last 100 eps): {metrics['mean_final_reward']:.2f} ± {metrics['std_final_reward']:.2f}")
    print(f"Results saved to {save_dir}")
    print(f"{'='*60}\n")
    
    return all_rewards, metrics


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description='Train A2C (Separate Networks) agent')
    parser.add_argument('--env', type=str, default='Acrobot-v1',
                       help='Environment name')
    parser.add_argument('--episodes', type=int, default=1000,
                       help='Number of episodes')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4],
                       help='Random seeds')
    parser.add_argument('--save-dir', type=str, default='results/a2c_separate',
                       help='Save directory')
    parser.add_argument('--use-cnn', action='store_true',
                       help='Use CNN architecture (for Atari)')
    
    args = parser.parse_args()
    
    main(args.env, args.episodes, args.seeds, args.save_dir, args.use_cnn)