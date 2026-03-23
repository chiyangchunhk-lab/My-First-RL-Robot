import gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# Policy network: maps state -> action probabilities
class PolicyNet(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(obs_dim, 32),
            nn.ReLU(),
            nn.Linear(act_dim, nn.LogSoftmax(dim=-1))  # log-probs for stability
        )

    def forward(self, x):
        return self.fc(x)

def discount_rewards(rewards, gamma=0.99):
    """Compute discounted returns."""
    discounted = np.zeros_like(rewards, dtype=np.float32)
    running_sum = 0
    for t in reversed(range(len(rewards))):
        running_sum = rewards[t] + gamma * running_sum
        discounted[t] = running_sum
    return discounted

def train(env_name="CartPole-v1", episodes=500, gamma=0.99, lr=1e-2):
    env = gym.make(env_name)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    policy = PolicyNet(obs_dim, act_dim)
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    for ep in range(episodes):
        obs = env.reset()
        log_probs, rewards = [], []
        done = False

        while not done:
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
            logits = policy(obs_tensor)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)

            obs, reward, done, _ = env.step(action.item())
            log_probs.append(log_prob)
            rewards.append(reward)

        # Compute returns and normalize
        returns = discount_rewards(rewards, gamma)
        returns = torch.as_tensor(returns, dtype=torch.float32)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # Policy gradient loss
        loss = -torch.sum(torch.stack(log_probs) * returns)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Episode {ep+1}/{episodes}, Total Reward: {sum(rewards)}")

    env.close()

if __name__ == "__main__":
    train()
