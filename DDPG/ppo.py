import random
import gymnasium as gym
import numpy as np
from tqdm import tqdm
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import rl_utils


class PolicyNetContinuous(torch.nn.Module):
    ''' 连续动作策略网络，输出均值和标准差 '''

    def __init__(self, state_dim, hidden_dim, action_dim):
        super(PolicyNetContinuous, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc_mu = torch.nn.Linear(hidden_dim, action_dim)
        self.fc_std = torch.nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        mu = torch.tanh(self.fc_mu(x)) * 2  # 输出在[-2, 2]之间，适合连续动作
        std = F.softplus(self.fc_std(x)) + 0.01  # 保证标准差为正且不为0
        return mu, std


class ValueNet(torch.nn.Module):
    ''' 价值网络 '''

    def __init__(self, state_dim, hidden_dim):
        super(ValueNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class PPOContinuous:
    ''' 处理连续动作的PPO算法 '''

    def __init__(self, state_dim, hidden_dim, action_dim, actor_lr, critic_lr,
                 lmbda, epochs, eps, gamma, device):
        self.actor = PolicyNetContinuous(state_dim, hidden_dim, action_dim).to(device)
        self.critic = ValueNet(state_dim, hidden_dim).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.gamma = gamma
        self.lmbda = lmbda
        self.epochs = epochs  # 一条序列的数据用来训练的轮数
        self.eps = eps  # PPO中截断范围的参数
        self.device = device
        self.action_dim = action_dim

    def take_action(self, state):
        ''' 根据策略网络采样动作 '''
        # 处理状态输入
        if isinstance(state, tuple):
            state = state[0]
        if isinstance(state, np.ndarray):
            state = torch.tensor(state, dtype=torch.float).to(self.device)
        if state.dim() == 1:
            state = state.unsqueeze(0)

        mu, std = self.actor(state)
        action_dist = torch.distributions.Normal(mu, std)
        action = action_dist.sample()
        return action.detach().cpu().numpy()[0]

    def compute_advantages(self, rewards, states, next_states, dones):
        ''' 计算优势函数 '''
        with torch.no_grad():
            td_target = torch.zeros_like(rewards).to(self.device)
            advantages = torch.zeros_like(rewards).to(self.device)

            # 计算TD目标
            values = self.critic(states)
            next_values = self.critic(next_states)

            for t in reversed(range(len(rewards))):
                if t == len(rewards) - 1:
                    td_target[t] = rewards[t] + self.gamma * next_values[t] * (1 - dones[t])
                else:
                    td_target[t] = rewards[t] + self.gamma * values[t + 1] * (1 - dones[t])

                delta = td_target[t] - values[t]
                if t == len(rewards) - 1:
                    advantages[t] = delta
                else:
                    advantages[t] = delta + self.gamma * self.lmbda * advantages[t + 1]

        return td_target, advantages

    def update(self, transition_dict):
        ''' 更新策略网络和价值网络 '''
        states = torch.tensor(np.array(transition_dict['states']), dtype=torch.float).to(self.device)
        actions = torch.tensor(np.array(transition_dict['actions']), dtype=torch.float).to(self.device)
        rewards = torch.tensor(transition_dict['rewards'], dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(np.array(transition_dict['next_states']), dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'], dtype=torch.float).view(-1, 1).to(self.device)

        # 计算旧策略的动作概率
        with torch.no_grad():
            old_mu, old_std = self.actor(states)
            old_action_dist = torch.distributions.Normal(old_mu, old_std)
            old_log_probs = old_action_dist.log_prob(actions).sum(dim=1, keepdim=True)

            # 计算优势函数
            td_target, advantages = self.compute_advantages(rewards, states, next_states, dones)
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)  # 归一化

        # 多次训练
        for _ in range(self.epochs):
            # 计算新策略的动作概率
            mu, std = self.actor(states)
            action_dist = torch.distributions.Normal(mu, std)
            log_probs = action_dist.log_prob(actions).sum(dim=1, keepdim=True)

            # 计算策略比率
            ratio = torch.exp(log_probs - old_log_probs)

            # 计算PPO损失
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.eps, 1 + self.eps) * advantages
            actor_loss = torch.mean(-torch.min(surr1, surr2))

            # 更新策略网络
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)  # 梯度裁剪
            self.actor_optimizer.step()

            # 更新价值网络
            value_loss = torch.mean(F.mse_loss(self.critic(states), td_target.detach()))
            self.critic_optimizer.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)  # 梯度裁剪
            self.critic_optimizer.step()


# PPO超参数
actor_lr = 3e-4
critic_lr = 1e-3
num_episodes = 500  # 增加训练回合数
hidden_dim = 64
gamma = 0.99
lmbda = 0.95  # GAE参数
epochs = 10  # PPO更新轮数
eps = 0.2  # PPO截断参数
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

env_name = 'MountainCarContinuous-v0'
env = gym.make(env_name)

# 设置随机种子
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
env.reset(seed=0)

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

print(f"State dimension: {state_dim}")
print(f"Action dimension: {action_dim}")

# 创建PPO智能体
agent = PPOContinuous(state_dim, hidden_dim, action_dim, actor_lr, critic_lr,
                      lmbda, epochs, eps, gamma, device)


# 训练PPO智能体（修改训练函数以适应on-policy算法）
def train_on_policy_agent(env, agent, num_episodes):
    return_list = []

    for i in range(10):
        with tqdm(total=int(num_episodes / 10), desc=f'Iteration {i + 1}') as pbar:
            for i_episode in range(int(num_episodes / 10)):
                episode_return = 0
                transition_dict = {
                    'states': [],
                    'actions': [],
                    'next_states': [],
                    'rewards': [],
                    'dones': []
                }

                state, _ = env.reset()
                done = False
                truncated = False

                while not (done or truncated):
                    action = agent.take_action(state)
                    next_state, reward, done, truncated, _ = env.step(action)

                    # MountainCarContinuous的特殊处理：更积极的奖励信号
                    position, velocity = next_state
                    # 添加额外奖励：鼓励到达山顶
                    if position >= 0.45:  # 目标位置是0.5
                        reward += 10.0
                    # 鼓励提高速度
                    reward += abs(velocity) * 0.1

                    transition_dict['states'].append(state)
                    transition_dict['actions'].append(action)
                    transition_dict['next_states'].append(next_state)
                    transition_dict['rewards'].append(reward)
                    transition_dict['dones'].append(done)

                    state = next_state
                    episode_return += reward

                    if done or truncated:
                        break

                # 更新智能体
                agent.update(transition_dict)
                return_list.append(episode_return)

                if (i_episode + 1) % 10 == 0:
                    pbar.set_postfix({
                        'episode': f'{(i_episode + 1) + i * int(num_episodes / 10)}/{num_episodes}',
                        'return': f'{np.mean(return_list[-10:]):.2f}'
                    })
                pbar.update(1)

    return return_list


# 训练PPO智能体
ppo_return_list = train_on_policy_agent(env, agent, num_episodes)

# 绘制PPO结果
episodes_list = list(range(len(ppo_return_list)))
plt.figure(figsize=(12, 8))

plt.subplot(1, 2, 1)
plt.plot(episodes_list, ppo_return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('PPO on {}'.format(env_name))

plt.subplot(1, 2, 2)
mv_return = rl_utils.moving_average(ppo_return_list, 19)
plt.plot(episodes_list, mv_return)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('PPO (Moving Average) on {}'.format(env_name))

plt.tight_layout()
plt.show()

# 输出训练结果摘要
print(f"\nTraining completed!")
print(f"Final 10 episodes average return: {np.mean(ppo_return_list[-10:]):.2f}")
print(f"Best episode return: {np.max(ppo_return_list):.2f}")
print(f"Average return over all episodes: {np.mean(ppo_return_list):.2f}")


# 测试训练好的智能体
def test_agent(env, agent, num_test=5):
    test_returns = []

    for _ in range(num_test):
        state, _ = env.reset()
        done = False
        truncated = False
        episode_return = 0

        while not (done or truncated):
            action = agent.take_action(state)
            next_state, reward, done, truncated, _ = env.step(action)
            episode_return += reward
            state = next_state

        test_returns.append(episode_return)

    return test_returns


# 测试智能体
test_returns = test_agent(env, agent, num_test=10)
print(f"\nTest Results (10 episodes):")
print(f"Average test return: {np.mean(test_returns):.2f}")
print(f"Max test return: {np.max(test_returns):.2f}")
print(f"Min test return: {np.min(test_returns):.2f}")