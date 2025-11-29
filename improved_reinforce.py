"""
REINFORCE (Monte-Carlo Policy Gradient) Implementation
Implements the classic policy gradient algorithm with baseline option.
Improved version with better hyperparameters and reward shaping.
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
    compute_returns, plot_rewards,
    save_checkpoint, load_checkpoint, save_metrics
)
torch.backends.cudnn.benchmark = True

class REINFORCE:
    """
    REINFORCE algorithm with optional baseline.
    Uses Monte-Carlo policy gradient updates.
    """
    def __init__(self, 
                 env_name: str,
                 use_baseline: bool = True,
                 lr_policy: float = 3e-4,
                 lr_value: float = 1e-3,
                 gamma: float = 0.99,
                 entropy_coef: float = 0.1,
                 hidden_dim: int = 256,
                 use_cnn: bool = False,
                 seed: int = 0):
        """
        Initialize REINFORCE agent.
        
        Args:
            env_name: Gymnasium environment name
            use_baseline: Whether to use value function baseline
            lr_policy: Learning rate for policy network
            lr_value: Learning rate for value network (if baseline)
            gamma: Discount factor
            entropy_coef: Entropy regularization coefficient
            hidden_dim: Hidden dimension for networks
            use_cnn: Whether to use CNN architecture (for images)
            seed: Random seed
        """
        self.env_name = env_name
        self.use_baseline = use_baseline
        self.gamma = gamma
        self.entropy_coef = entropy_coef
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
            self.obs_shape = (4, 84, 84) # 4 stacked frames
        else:
            self.obs_shape = self.env.observation_space.shape
        
        self.action_dim = self.env.action_space.n
        
        # Initialize policy network
        self.policy = PolicyNetwork(
            self.obs_shape, 
            self.action_dim, 
            hidden_dim=hidden_dim,
            use_cnn=use_cnn
        ).to(device)
        
        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=lr_policy)
        
        # Initialize value network (baseline)
        if self.use_baseline:
            self.value_net = ValueNetwork(
                self.obs_shape,
                hidden_dim=hidden_dim,
                use_cnn=use_cnn
            ).to(device)
            self.value_optimizer = optim.Adam(self.value_net.parameters(), lr=lr_value)
        else:
            self.value_net = None
        
        # Episode storage
        self.episode_rewards = []
        self.episode_log_probs = []
        self.episode_states = []
        self.episode_entropies = []
        
        # Frame stacking for Atari
        self.use_cnn = use_cnn
        if use_cnn:
            self.frame_stack = deque(maxlen=4)
        
        # Exploration parameters
        self.warmup_episodes = 100
        self.epsilon_start = 0.5
        self.epsilon_end = 0.0
    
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
    
    def shape_reward(self, reward, state, done):
        """
        Shape rewards to provide better learning signal.
        For Acrobot: encourage upward movement.
        """
        if self.env_name == 'Acrobot-v1':
            # Reward for getting closer to goal (upward position)
            # state[0] is cos(theta1), state[1] is sin(theta1)
            height_reward = 100 * abs(state[0])  # Encourage upward movement
            shaped_reward = reward + height_reward
            return shaped_reward
        else:
            return reward
    
    def select_action(self, state, episode=0):
        """Select action using current policy with optional epsilon-greedy exploration."""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        
        # Epsilon-greedy warmup for exploration
        if episode < self.warmup_episodes:
            epsilon = self.epsilon_start - (self.epsilon_start - self.epsilon_end) * (episode / self.warmup_episodes)
            if np.random.random() < epsilon:
                # FIX: Create action tensor on the correct device
                action = torch.tensor(self.env.action_space.sample(), device=device)
                log_prob = self.policy.get_log_prob(state_tensor, action)
                entropy = self.policy.get_entropy(state_tensor)
                return action.item(), log_prob, entropy
        
        with torch.no_grad():
            action = self.policy.get_action(state_tensor)
        
        # Get log prob and entropy for training
        log_prob = self.policy.get_log_prob(state_tensor, action)
        entropy = self.policy.get_entropy(state_tensor)
        
        return action.item(), log_prob, entropy
    
    def store_transition(self, reward, log_prob, state, entropy):
        """Store transition data."""
        self.episode_rewards.append(reward)
        self.episode_log_probs.append(log_prob)
        self.episode_states.append(state)
        self.episode_entropies.append(entropy)
    
    def update(self):
        """
        Update policy using REINFORCE algorithm.
        Performs update after each episode.
        """
        # Compute returns
        returns = compute_returns(self.episode_rewards, self.gamma)
        returns = torch.FloatTensor(returns).to(device)
        
        # Stack all episode data
        log_probs = torch.stack(self.episode_log_probs)
        entropies = torch.stack(self.episode_entropies)
        
        # Compute baseline if used
        if self.use_baseline:
            states = torch.FloatTensor(np.array(self.episode_states)).to(device)
            values = self.value_net(states)
            advantages = returns - values.detach()
            
            # Improved normalization
            if len(advantages) > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            else:
                advantages = advantages - advantages.mean()
            
            # Update value network
            value_loss = nn.MSELoss()(values, returns)
            self.value_optimizer.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), 0.1)
            self.value_optimizer.step()
        else:
            # No baseline: use returns directly
            advantages = returns
            # Improved normalization
            if len(advantages) > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            else:
                advantages = advantages - advantages.mean()
        
        # Policy loss: -log_prob * advantage (negative for gradient ascent)
        policy_loss = -(log_probs * advantages).mean()
        
        # Entropy regularization (encourage exploration)
        entropy_loss = -entropies.mean()
        
        # Total loss
        total_loss = policy_loss + self.entropy_coef * entropy_loss
        
        # Update policy
        self.policy_optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.1)
        self.policy_optimizer.step()
        
        # Clear episode storage
        self.episode_rewards = []
        self.episode_log_probs = []
        self.episode_states = []
        self.episode_entropies = []
        
        return policy_loss.item(), entropy_loss.item()
    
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
        checkpoint_path = os.path.join(save_dir, f"reinforce_{self.env_name}_seed{self.seed}.pt")
        
        # Try to resume from checkpoint
        start_episode = 0
        all_rewards = []
        
        if resume and os.path.exists(checkpoint_path):
            start_episode, all_rewards = load_checkpoint(
                self.policy, self.policy_optimizer, checkpoint_path
            )
            print(f"Resuming from episode {start_episode}")
        
        for episode in range(start_episode, num_episodes):
            state, info = self.env.reset(seed=self.seed + episode)
            
            # Reset frame stack for Atari
            if self.use_cnn:
                self.frame_stack.clear()
                state = self.get_stacked_frames(state)
            
            episode_reward = 0
            raw_episode_reward = 0
            done = False
            truncated = False
            
            while not (done or truncated):
                # Select action with epsilon-greedy during warmup
                action, log_prob, entropy = self.select_action(state, episode)
                
                # Take action in environment
                next_state, reward, done, truncated, info = self.env.step(action)
                
                # Track raw reward
                raw_episode_reward += reward
                
                # Shape reward for better learning
                shaped_reward = self.shape_reward(reward, state, done)
                
                if self.use_cnn:
                    next_state = self.get_stacked_frames(next_state)
                
                # Store transition with shaped reward
                self.store_transition(shaped_reward, log_prob, state, entropy)
                
                episode_reward += shaped_reward
                state = next_state
            
            # Update policy after episode
            policy_loss, entropy_loss = self.update()
            
            # Record raw reward (for fair comparison)
            all_rewards.append(raw_episode_reward)
            
            # Learning rate decay
            if (episode + 1) % 100 == 0:
                for param_group in self.policy_optimizer.param_groups:
                    param_group['lr'] *= 0.95
            
            # Logging
            if (episode + 1) % 10 == 0:
                avg_reward = np.mean(all_rewards[-100:]) if len(all_rewards) >= 100 else np.mean(all_rewards)
                current_lr = self.policy_optimizer.param_groups[0]['lr']
                print(f"Episode {episode + 1}/{num_episodes} | "
                      f"Reward: {raw_episode_reward:.2f} | "
                      f"Avg(100): {avg_reward:.2f} | "
                      f"Policy Loss: {policy_loss:.4f} | "
                      f"LR: {current_lr:.6f}")
            
            # Save checkpoint
            if (episode + 1) % checkpoint_interval == 0:
                save_checkpoint(
                    self.policy, self.policy_optimizer, 
                    episode + 1, all_rewards, checkpoint_path
                )
        
        self.env.close()
        return all_rewards


def main(env_name: str, num_episodes: int, seeds: list, 
         save_dir: str = "results", use_cnn: bool = False):
    """
    Main training function for REINFORCE across multiple seeds.
    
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
        print(f"Training REINFORCE on {env_name} with seed {seed}")
        print(f"{'='*60}\n")
        
        agent = REINFORCE(
            env_name=env_name,
            use_baseline=True,
            lr_policy=3e-4,
            lr_value=1e-3,
            gamma=0.99,
            entropy_coef=0.1,
            hidden_dim=256,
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
            os.path.join(save_dir, f"reinforce_{env_name}_seed{seed}_rewards.npy"),
            rewards
        )
    
    # Plot results
    plot_path = os.path.join(save_dir, f"reinforce_{env_name}_training.png")
    plot_rewards(
        all_rewards,
        plot_path,
        title=f"REINFORCE on {env_name}",
        window=100
    )
    
    # Compute and save statistics
    all_rewards_list = [all_rewards[seed] for seed in seeds]
    mean_final_rewards = [np.mean(rewards[-100:]) for rewards in all_rewards_list]
    
    metrics = {
        'algorithm': 'REINFORCE',
        'environment': env_name,
        'seeds': seeds,
        'num_episodes': num_episodes,
        'mean_final_reward': float(np.mean(mean_final_rewards)),
        'std_final_reward': float(np.std(mean_final_rewards)),
        'all_seeds_final_rewards': [float(x) for x in mean_final_rewards]
    }
    
    save_metrics(metrics, os.path.join(save_dir, f"reinforce_{env_name}_metrics.json"))
    
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Mean final reward (last 100 eps): {metrics['mean_final_reward']:.2f} ± {metrics['std_final_reward']:.2f}")
    print(f"Results saved to {save_dir}")
    print(f"{'='*60}\n")
    
    return all_rewards, metrics


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description='Train REINFORCE agent')
    parser.add_argument('--env', type=str, default='Acrobot-v1',
                       help='Environment name')
    parser.add_argument('--episodes', type=int, default=1000,
                       help='Number of episodes')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4],
                       help='Random seeds')
    parser.add_argument('--save-dir', type=str, default='results/reinforce',
                       help='Save directory')
    parser.add_argument('--use-cnn', action='store_true',
                       help='Use CNN architecture (for Atari)')
    
    args = parser.parse_args()
    
    main(args.env, args.episodes, args.seeds, args.save_dir, args.use_cnn)