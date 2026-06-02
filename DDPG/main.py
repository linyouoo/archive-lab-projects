import random
import gymnasium as gym
import numpy as np
from tqdm import tqdm
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import rl_utils


class PolicyNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim, action_bound):
        super(PolicyNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, action_dim)
        self.action_bound = action_bound  # action_bound是环境可以接受的动作最大值

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return torch.tanh(self.fc2(x)) * self.action_bound


class QValueNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(QValueNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x, a):
        cat = torch.cat([x, a], dim=1)  # 拼接状态和动作
        x = F.relu(self.fc1(cat))
        x = F.relu(self.fc2(x))
        return self.fc_out(x)


class DDPG:
    ''' DDPG算法 '''

    def __init__(self, state_dim, hidden_dim, action_dim, action_bound, sigma, actor_lr, critic_lr, tau, gamma, device):
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim, action_bound).to(device)
        self.critic = QValueNet(state_dim, hidden_dim, action_dim).to(device)
        self.target_actor = PolicyNet(state_dim, hidden_dim, action_dim, action_bound).to(device)
        self.target_critic = QValueNet(state_dim, hidden_dim, action_dim).to(device)
        # 初始化目标价值网络并设置和价值网络相同的参数
        self.target_critic.load_state_dict(self.critic.state_dict())
        # 初始化目标策略网络并设置和策略相同的参数
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.gamma = gamma
        self.sigma = sigma  # 高斯噪声的标准差,均值直接设为0
        self.tau = tau  # 目标网络软更新参数
        self.action_dim = action_dim
        self.action_bound = action_bound
        self.device = device

    def take_action(self, state):
        # 修复：正确处理各种类型的状态输入
        # 如果状态是元组（Gymnasium环境的返回值），提取第一个元素（observation）
        if isinstance(state, tuple):
            state = state[0]  # 取元组的第一个元素，即观察值

        # 如果状态是numpy数组，转换为张量
        if isinstance(state, np.ndarray):
            state_tensor = torch.tensor(state, dtype=torch.float).to(self.device)
        elif isinstance(state, list):
            # 如果是空列表或维度不对的列表，直接返回随机动作
            if not state or len(state) == 0:
                action = np.random.uniform(-self.action_bound, self.action_bound, self.action_dim)
                return np.clip(action, -self.action_bound, self.action_bound)
            state_tensor = torch.tensor(state, dtype=torch.float).to(self.device)
        else:
            # 其他类型，尝试直接转换
            try:
                state_tensor = torch.tensor(state, dtype=torch.float).to(self.device)
            except:
                # 如果转换失败，返回随机动作
                action = np.random.uniform(-self.action_bound, self.action_bound, self.action_dim)
                return np.clip(action, -self.action_bound, self.action_bound)

        # 确保状态有正确的维度 [batch_size, state_dim]
        if state_tensor.dim() == 1:
            state_tensor = state_tensor.unsqueeze(0)

        # 检查状态维度是否正确
        if state_tensor.shape[-1] != self.actor.fc1.in_features:
            # 如果状态维度不正确，返回随机动作
            action = np.random.uniform(-self.action_bound, self.action_bound, self.action_dim)
            return np.clip(action, -self.action_bound, self.action_bound)

        # 获取动作
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy()[0]

        # 给动作添加噪声，增加探索
        if self.action_dim == 1:
            action = action + self.sigma * np.random.randn()
        else:
            action = action + self.sigma * np.random.randn(self.action_dim)

        # 裁剪动作到有效范围
        return np.clip(action, -self.action_bound, self.action_bound)

    def soft_update(self, net, target_net):
        for param_target, param in zip(target_net.parameters(), net.parameters()):
            param_target.data.copy_(param_target.data * (1.0 - self.tau) + param.data * self.tau)

    def update(self, transition_dict):
        # 修复：高效转换数据为张量
        states = np.array(transition_dict['states'])
        # 检查并确保状态维度正确
        if states.ndim == 1:
            states = states.reshape(-1, self.actor.fc1.in_features)
        states = torch.tensor(states, dtype=torch.float).to(self.device)

        # 处理动作
        actions = np.array(transition_dict['actions'])
        if actions.ndim == 1:
            actions = actions.reshape(-1, self.action_dim)
        actions = torch.tensor(actions, dtype=torch.float).to(self.device)

        rewards = torch.tensor(transition_dict['rewards'], dtype=torch.float).view(-1, 1).to(self.device)

        next_states = np.array(transition_dict['next_states'])
        if next_states.ndim == 1:
            next_states = next_states.reshape(-1, self.actor.fc1.in_features)
        next_states = torch.tensor(next_states, dtype=torch.float).to(self.device)

        dones = torch.tensor(transition_dict['dones'], dtype=torch.float).view(-1, 1).to(self.device)

        # 计算目标Q值
        with torch.no_grad():
            next_q_values = self.target_critic(next_states, self.target_actor(next_states))
            q_targets = rewards + self.gamma * next_q_values * (1 - dones)

        # 更新critic
        critic_loss = torch.mean(F.mse_loss(self.critic(states, actions), q_targets))
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # 更新actor
        actor_loss = -torch.mean(self.critic(states, self.actor(states)))
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # 软更新目标网络
        self.soft_update(self.actor, self.target_actor)
        self.soft_update(self.critic, self.target_critic)


# 超参数调整
actor_lr = 1e-4
critic_lr = 1e-3
num_episodes = 200
hidden_dim = 64
gamma = 0.99
tau = 0.005  # 软更新参数
buffer_size = 10000
minimal_size = 1000
batch_size = 64
sigma = 0.1  # 高斯噪声标准差（MountainCarContinuous可能需要更多探索）
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

env_name = 'MountainCarContinuous-v0'
env = gym.make(env_name)

# 设置随机种子
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
env.reset(seed=0)

replay_buffer = rl_utils.ReplayBuffer(buffer_size)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
action_bound = env.action_space.high[0]  # 动作最大值

print(f"State dimension: {state_dim}")
print(f"Action dimension: {action_dim}")
print(f"Action bound: {action_bound}")

agent = DDPG(state_dim, hidden_dim, action_dim, action_bound, sigma, actor_lr, critic_lr, tau, gamma, device)

# 训练DDPG智能体
ddpg_return_list = rl_utils.train_off_policy_agent(env, agent, num_episodes, replay_buffer, minimal_size, batch_size)

# 绘制DDPG结果
episodes_list = list(range(len(ddpg_return_list)))
plt.figure(figsize=(12, 8))

plt.subplot(1, 2, 1)
plt.plot(episodes_list, ddpg_return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('DDPG on {}'.format(env_name))

plt.subplot(1, 2, 2)
mv_return = rl_utils.moving_average(ddpg_return_list, 9)
plt.plot(episodes_list, mv_return)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('DDPG (Moving Average) on {}'.format(env_name))

plt.tight_layout()
plt.show()

# 输出训练结果摘要
print(f"\nTraining completed!")
print(f"Final 10 episodes average return: {np.mean(ddpg_return_list[-10:]):.2f}")
print(f"Best episode return: {np.max(ddpg_return_list):.2f}")
print(f"Average return over all episodes: {np.mean(ddpg_return_list):.2f}")