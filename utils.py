"""
Base Utilities and Helper Functions for RL Homework
Contains shared classes and functions for policy gradient algorithms
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Dict
import os
import json

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


class PolicyNetwork(nn.Module):
    """
    Policy Network for discrete action spaces.
    Supports both MLP (for vector observations) and CNN (for image observations).
    """
    def __init__(self, obs_shape, action_dim, hidden_dim=128, use_cnn=False):
        super(PolicyNetwork, self).__init__()
        self.use_cnn = use_cnn
        
        if use_cnn:
            # CNN for image observations (Atari)
            # Input: (batch, channels, height, width)
            self.conv = nn.Sequential(
                nn.Conv2d(obs_shape[0], 32, kernel_size=8, stride=4),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=4, stride=2),
                nn.ReLU(),
                nn.Conv2d(64, 64, kernel_size=3, stride=1),
                nn.ReLU(),
                nn.Flatten()
            )
            
            # Calculate conv output size
            with torch.no_grad():
                sample = torch.zeros(1, *obs_shape)
                conv_out_size = self.conv(sample).shape[1]
            
            self.fc = nn.Sequential(
                nn.Linear(conv_out_size, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, action_dim)
            )
        else:
            # MLP for vector observations
            self.fc = nn.Sequential(
                nn.Linear(obs_shape[0], hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, action_dim)
            )
    
    def forward(self, x):
        if self.use_cnn:
            x = self.conv(x)
        return self.fc(x)
    
    def get_action_probs(self, x):
        """Get action probabilities using softmax."""
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)
    
    def get_action(self, x, deterministic=False):
        """Sample action from policy."""
        probs = self.get_action_probs(x)
        if deterministic:
            action = torch.argmax(probs, dim=-1)
        else:
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
        return action
    
    def get_log_prob(self, x, actions):
        """Get log probability of actions."""
        probs = self.get_action_probs(x)
        dist = torch.distributions.Categorical(probs)
        return dist.log_prob(actions)
    
    def get_entropy(self, x):
        """Get entropy of the policy distribution."""
        probs = self.get_action_probs(x)
        dist = torch.distributions.Categorical(probs)
        return dist.entropy()


class ValueNetwork(nn.Module):
    """
    Value Network (Critic) for state value estimation.
    Supports both MLP and CNN architectures.
    """
    def __init__(self, obs_shape, hidden_dim=128, use_cnn=False):
        super(ValueNetwork, self).__init__()
        self.use_cnn = use_cnn
        
        if use_cnn:
            # CNN for image observations
            self.conv = nn.Sequential(
                nn.Conv2d(obs_shape[0], 32, kernel_size=8, stride=4),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=4, stride=2),
                nn.ReLU(),
                nn.Conv2d(64, 64, kernel_size=3, stride=1),
                nn.ReLU(),
                nn.Flatten()
            )
            
            with torch.no_grad():
                sample = torch.zeros(1, *obs_shape)
                conv_out_size = self.conv(sample).shape[1]
            
            self.fc = nn.Sequential(
                nn.Linear(conv_out_size, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
        else:
            # MLP for vector observations
            self.fc = nn.Sequential(
                nn.Linear(obs_shape[0], hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
    
    def forward(self, x):
        if self.use_cnn:
            x = self.conv(x)
        return self.fc(x).squeeze(-1)


class SharedNetwork(nn.Module):
    """
    Shared encoder network with separate policy and value heads.
    Used for A2C with shared architecture.
    """
    def __init__(self, obs_shape, action_dim, hidden_dim=128, use_cnn=False):
        super(SharedNetwork, self).__init__()
        self.use_cnn = use_cnn
        
        if use_cnn:
            # Shared CNN encoder
            self.encoder = nn.Sequential(
                nn.Conv2d(obs_shape[0], 32, kernel_size=8, stride=4),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=4, stride=2),
                nn.ReLU(),
                nn.Conv2d(64, 64, kernel_size=3, stride=1),
                nn.ReLU(),
                nn.Flatten()
            )
            
            with torch.no_grad():
                sample = torch.zeros(1, *obs_shape)
                conv_out_size = self.encoder(sample).shape[1]
            
            self.shared_fc = nn.Sequential(
                nn.Linear(conv_out_size, hidden_dim),
                nn.ReLU()
            )
        else:
            # Shared MLP encoder
            self.encoder = nn.Sequential(
                nn.Linear(obs_shape[0], hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU()
            )
            self.shared_fc = nn.Identity()
        
        # Policy head
        self.policy_head = nn.Linear(hidden_dim, action_dim)
        
        # Value head
        self.value_head = nn.Linear(hidden_dim, 1)
    
    def forward(self, x):
        """Returns both policy logits and value estimate."""
        if self.use_cnn:
            features = self.encoder(x)
            features = self.shared_fc(features)
        else:
            features = self.encoder(x)
        
        policy_logits = self.policy_head(features)
        value = self.value_head(features).squeeze(-1)
        
        return policy_logits, value
    
    def get_action_probs(self, x):
        """Get action probabilities."""
        logits, _ = self.forward(x)
        return F.softmax(logits, dim=-1)
    
    def get_value(self, x):
        """Get value estimate."""
        _, value = self.forward(x)
        return value


def compute_returns(rewards: List[float], gamma: float = 0.99) -> np.ndarray:
    """
    Compute Monte-Carlo returns (for REINFORCE).
    
    Args:
        rewards: List of rewards for an episode
        gamma: Discount factor
    
    Returns:
        Array of returns for each timestep
    """
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    return np.array(returns, dtype=np.float32)


def compute_advantages(rewards: np.ndarray, values: np.ndarray, 
                       gamma: float = 0.99, normalize: bool = True) -> np.ndarray:
    """
    Compute vanilla advantages (for A2C without GAE).
    Advantage = Q(s,a) - V(s) ≈ r + γV(s') - V(s)
    
    Args:
        rewards: Array of rewards
        values: Array of value estimates
        gamma: Discount factor
        normalize: Whether to normalize advantages
    
    Returns:
        Array of advantages
    """
    advantages = np.zeros_like(rewards)
    for t in range(len(rewards) - 1):
        advantages[t] = rewards[t] + gamma * values[t + 1] - values[t]
    # For terminal state
    advantages[-1] = rewards[-1] - values[-1]
    
    if normalize:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    
    return advantages


def compute_gae(rewards: np.ndarray, values: np.ndarray, dones: np.ndarray,
                gamma: float = 0.99, lambda_: float = 0.95) -> np.ndarray:
    """
    Compute Generalized Advantage Estimation (GAE).
    
    Args:
        rewards: Array of rewards
        values: Array of value estimates
        dones: Array of done flags
        gamma: Discount factor
        lambda_: GAE lambda parameter
    
    Returns:
        Array of GAE advantages
    """
    advantages = np.zeros_like(rewards)
    last_gae = 0
    
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_value = 0
        else:
            next_value = values[t + 1]
        
        delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
        advantages[t] = last_gae = delta + gamma * lambda_ * (1 - dones[t]) * last_gae
    
    return advantages


def normalize_advantages(advantages: np.ndarray) -> np.ndarray:
    """Normalize advantages for stable training."""
    return (advantages - advantages.mean()) / (advantages.std() + 1e-8)


def plot_rewards(rewards_per_seed: Dict[int, List[float]], 
                 save_path: str, 
                 title: str = "Training Rewards",
                 window: int = 100):
    """
    Plot training rewards across multiple seeds with mean and std.
    
    Args:
        rewards_per_seed: Dictionary mapping seed -> list of episode rewards
        save_path: Path to save the plot
        title: Plot title
        window: Window size for moving average
    """
    plt.figure(figsize=(12, 6))
    
    # Convert to array for easier computation
    max_episodes = max(len(rewards) for rewards in rewards_per_seed.values())
    all_rewards = []
    
    for seed, rewards in rewards_per_seed.items():
        all_rewards.append(rewards)
        # Plot individual seed (light)
        plt.plot(rewards, alpha=0.2, linewidth=0.5)
    
    # Pad shorter runs with NaN
    padded_rewards = []
    for rewards in all_rewards:
        padded = np.full(max_episodes, np.nan)
        padded[:len(rewards)] = rewards
        padded_rewards.append(padded)
    
    rewards_array = np.array(padded_rewards)
    
    # Compute mean and std (ignoring NaN)
    mean_rewards = np.nanmean(rewards_array, axis=0)
    std_rewards = np.nanstd(rewards_array, axis=0)
    
    # Compute moving average
    def moving_average(data, window_size):
        return np.convolve(data, np.ones(window_size)/window_size, mode='valid')
    
    if len(mean_rewards) >= window:
        smoothed_mean = moving_average(mean_rewards, window)
        smoothed_std = moving_average(std_rewards, window)
        x = np.arange(window-1, len(mean_rewards))
        
        plt.plot(x, smoothed_mean, linewidth=2, label='Mean', color='blue')
        plt.fill_between(x, 
                         smoothed_mean - smoothed_std, 
                         smoothed_mean + smoothed_std,
                         alpha=0.3, color='blue', label='Std Dev')
    else:
        plt.plot(mean_rewards, linewidth=2, label='Mean', color='blue')
    
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {save_path}")


def save_checkpoint(model, optimizer, episode, rewards, filepath):
    """Save model checkpoint safely, creating all parent dirs."""
    import os
    import torch

    # Fix environment names like "ALE/Adventure-v5"
    safe_filepath = filepath.replace("/", "_").replace("\\", "_")

    # Ensure directory exists
    ckpt_dir = os.path.dirname(safe_filepath)
    if ckpt_dir != "":
        os.makedirs(ckpt_dir, exist_ok=True)

    checkpoint = {
        'episode': episode,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'rewards': rewards
    }

    torch.save(checkpoint, safe_filepath)



def load_checkpoint(model, optimizer, filepath):
    """Load model checkpoint."""
    if os.path.exists(filepath):
        checkpoint = torch.load(filepath, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        episode = checkpoint['episode']
        rewards = checkpoint['rewards']
        print(f"Checkpoint loaded from episode {episode}")
        return episode, rewards
    return 0, []


def save_metrics(metrics: Dict, filepath: str):
    """Save metrics to JSON file."""
    with open(filepath, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {filepath}")


def compute_convergence_episode(rewards: List[float], 
                                 threshold: float = 0.05, 
                                 window: int = 50) -> int:
    """
    Compute convergence episode: when reward stabilizes within threshold for window episodes.
    
    Args:
        rewards: List of episode rewards
        threshold: Percentage threshold for stability (default 5%)
        window: Number of episodes to check for stability
    
    Returns:
        Episode number where convergence occurred, or -1 if not converged
    """
    if len(rewards) < window:
        return -1
    
    for i in range(len(rewards) - window + 1):
        window_rewards = rewards[i:i+window]
        mean_reward = np.mean(window_rewards)
        if mean_reward == 0:
            continue
        std_reward = np.std(window_rewards)
        cv = std_reward / abs(mean_reward)  # Coefficient of variation
        
        if cv <= threshold:
            return i + window
    
    return -1


def preprocess_atari_frame(frame):
    """
    Preprocess Atari frame: grayscale and resize.
    
    Args:
        frame: RGB frame from Atari environment
    
    Returns:
        Preprocessed grayscale frame
    """
    import cv2
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    # Resize to 84*84
    resized = cv2.resize(gray, (84,84), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0
