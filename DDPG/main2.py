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
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = torch.nn.Linear(hidden_dim, action_dim)
        self.action_bound = action_bound

        # 初始化权重
        torch.nn.init.xavier_uniform_(self.fc1.weight, gain=0.01)
        torch.nn.init.xavier_uniform_(self.fc2.weight, gain=0.01)
        torch.nn.init.xavier_uniform_(self.fc3.weight, gain=0.01)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.fc3(x)) * self.action_bound


class QValueNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(QValueNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = torch.nn.Linear(hidden_dim, 1)

        # 初始化权重
        torch.nn.init.xavier_uniform_(self.fc1.weight, gain=0.01)
        torch.nn.init.xavier_uniform_(self.fc2.weight, gain=0.01)
        torch.nn.init.xavier_uniform_(self.fc3.weight, gain=0.01)
        torch.nn.init.xavier_uniform_(self.fc_out.weight, gain=0.01)

    def forward(self, x, a):
        cat = torch.cat([x, a], dim=1)
        x = F.relu(self.fc1(cat))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc_out(x)


class DDPG:
    ''' 改进的DDPG算法 '''

    def __init__(self, state_dim, hidden_dim, action_dim, action_bound,
                 sigma, actor_lr, critic_lr, tau, gamma, device,
                 noise_decay=0.995, min_sigma=0.01, clip_grad_norm=1.0):
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim, action_bound).to(device)
        self.critic = QValueNet(state_dim, hidden_dim, action_dim).to(device)
        self.target_actor = PolicyNet(state_dim, hidden_dim, action_dim, action_bound).to(device)
        self.target_critic = QValueNet(state_dim, hidden_dim, action_dim).to(device)

        # 硬拷贝初始权重
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.target_actor.load_state_dict(self.actor.state_dict())

        # 冻结目标网络的梯度
        for param in self.target_actor.parameters():
            param.requires_grad = False
        for param in self.target_critic.parameters():
            param.requires_grad = False

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

        # 学习率调度器
        self.actor_scheduler = torch.optim.lr_scheduler.StepLR(self.actor_optimizer, step_size=500, gamma=0.5)
        self.critic_scheduler = torch.optim.lr_scheduler.StepLR(self.critic_optimizer, step_size=500, gamma=0.5)

        self.gamma = gamma
        self.sigma = sigma  # 初始噪声标准差
        self.initial_sigma = sigma
        self.min_sigma = min_sigma
        self.noise_decay = noise_decay
        self.tau = tau
        self.action_dim = action_dim
        self.action_bound = action_bound
        self.device = device
        self.clip_grad_norm = clip_grad_norm
        self.total_steps = 0

        # 跟踪训练统计
        self.critic_losses = []
        self.actor_losses = []

    def take_action(self, state, evaluation=False):
        """根据状态选择动作"""
        # 统一状态处理
        if isinstance(state, tuple):
            state = state[0]

        # 转换为张量
        if isinstance(state, np.ndarray):
            state_tensor = torch.tensor(state, dtype=torch.float).to(self.device)
        else:
            state_tensor = torch.tensor([state], dtype=torch.float).to(self.device)

        # 确保正确的维度
        if state_tensor.dim() == 1:
            state_tensor = state_tensor.unsqueeze(0)

        # 获取确定性动作
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy()[0]

        # 如果不是评估模式，添加探索噪声
        if not evaluation:
            # 衰减噪声
            self.sigma = max(self.min_sigma, self.sigma * self.noise_decay)

            # 添加噪声
            noise = self.sigma * np.random.randn(self.action_dim)
            action = action + noise

            # 周期性增加探索（防止过早收敛到局部最优）
            if self.total_steps % 1000 == 0 and self.sigma > self.min_sigma:
                self.sigma = min(self.initial_sigma, self.sigma * 1.5)

        # 裁剪动作到有效范围
        action = np.clip(action, -self.action_bound, self.action_bound)
        self.total_steps += 1

        return action

    def soft_update(self, net, target_net):
        """软更新目标网络"""
        for param_target, param in zip(target_net.parameters(), net.parameters()):
            param_target.data.copy_(param_target.data * (1.0 - self.tau) + param.data * self.tau)

    def update(self, transitions):
        """更新网络参数 - 修复版，适配rl_utils的ReplayBuffer"""
        # rl_utils.ReplayBuffer.sample() 返回的是元组列表
        # 我们需要将其转换为批量的张量

        if transitions is None or len(transitions) == 0:
            return 0

        # 解包批量数据
        batch_states, batch_actions, batch_rewards, batch_next_states, batch_dones = zip(*transitions)

        # 转换为numpy数组，然后转换为张量
        states = torch.tensor(np.array(batch_states), dtype=torch.float).to(self.device)
        actions = torch.tensor(np.array(batch_actions), dtype=torch.float).to(self.device)
        rewards = torch.tensor(np.array(batch_rewards), dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(np.array(batch_next_states), dtype=torch.float).to(self.device)
        dones = torch.tensor(np.array(batch_dones), dtype=torch.float).view(-1, 1).to(self.device)

        # 确保正确的维度
        if states.dim() == 1:
            states = states.unsqueeze(1)
        if actions.dim() == 1:
            actions = actions.unsqueeze(1)
        if next_states.dim() == 1:
            next_states = next_states.unsqueeze(1)

        batch_size = states.shape[0]

        # ========== 更新Critic网络 ==========
        with torch.no_grad():
            next_actions = self.target_actor(next_states)
            next_q_values = self.target_critic(next_states, next_actions)
            q_targets = rewards + self.gamma * next_q_values * (1 - dones)

        current_q_values = self.critic(states, actions)
        critic_loss = F.mse_loss(current_q_values, q_targets)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.clip_grad_norm)

        self.critic_optimizer.step()

        # ========== 更新Actor网络 ==========
        # 延迟更新策略（每更新两次Critic更新一次Actor）
        if self.total_steps % 2 == 0:
            actor_loss = -self.critic(states, self.actor(states)).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.clip_grad_norm)

            self.actor_optimizer.step()

            # 软更新目标网络
            self.soft_update(self.actor, self.target_actor)
            self.soft_update(self.critic, self.target_critic)

            # 记录损失
            self.actor_losses.append(actor_loss.item())

        # 更新学习率
        self.actor_scheduler.step()
        self.critic_scheduler.step()

        # 记录损失
        self.critic_losses.append(critic_loss.item())

        return critic_loss.item()

    def save_model(self, path):
        """保存模型"""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'target_actor_state_dict': self.target_actor.state_dict(),
            'target_critic_state_dict': self.target_critic.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
        }, path)

    def load_model(self, path):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.target_actor.load_state_dict(checkpoint['target_actor_state_dict'])
        self.target_critic.load_state_dict(checkpoint['target_critic_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])


# ========== 超参数优化 ==========
actor_lr = 3e-4  # 降低学习率
critic_lr = 3e-4
num_episodes = 500  # 增加训练轮数
hidden_dim = 128  # 适度增加网络容量
gamma = 0.99
tau = 0.001  # 降低软更新率
buffer_size = 50000  # 适度增大回放缓冲区
minimal_size = 1000  # 最小样本数
batch_size = 128  # 增大批大小
sigma = 0.2  # 初始探索噪声
noise_decay = 0.998  # 噪声衰减率
min_sigma = 0.05  # 最小噪声
clip_grad_norm = 0.5  # 梯度裁剪阈值

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ========== 环境设置 ==========
env_name = 'MountainCarContinuous-v0'
env = gym.make(env_name)

# 设置随机种子
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
env.reset(seed=seed)

# 使用rl_utils的ReplayBuffer
replay_buffer = rl_utils.ReplayBuffer(buffer_size)

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
action_bound = env.action_space.high[0]

print(f"State dimension: {state_dim}")
print(f"Action dimension: {action_dim}")
print(f"Action bound: {action_bound}")
print(f"Device: {device}")

# ========== 创建智能体 ==========
agent = DDPG(
    state_dim, hidden_dim, action_dim, action_bound,
    sigma, actor_lr, critic_lr, tau, gamma, device,
    noise_decay=noise_decay, min_sigma=min_sigma,
    clip_grad_norm=clip_grad_norm
)

# ========== 训练智能体 ==========
ddpg_return_list = []
best_return = -float('inf')

for episode in tqdm(range(num_episodes), desc="Training"):
    state, _ = env.reset()
    episode_return = 0
    episode_length = 0

    while True:
        action = agent.take_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # MountainCarContinuous的奖励塑形
        # 位置在[-1.2, 0.6]之间，目标位置是0.5
        position = next_state[0]

        # 给予位置奖励（越靠近目标奖励越高）
        position_reward = 10.0 * (position + 0.5)  # 当position接近0.5时奖励增加

        # 速度奖励（鼓励移动）
        velocity = next_state[1]
        velocity_reward = 2.0 * abs(velocity)

        # 组合奖励
        shaped_reward = reward + position_reward + velocity_reward

        # 存储到经验回放缓冲区
        replay_buffer.add(state, action, shaped_reward, next_state, done)

        state = next_state
        episode_return += reward  # 记录原始奖励
        episode_length += 1

        # 更新网络
        if replay_buffer.size() > minimal_size:
            # 采样批量数据
            transitions = replay_buffer.sample(batch_size)
            if transitions:
                agent.update(transitions)

        if done:
            break

    ddpg_return_list.append(episode_return)

    # 保存最佳模型
    if episode_return > best_return:
        best_return = episode_return
        agent.save_model(f'best_ddpg_model_{env_name}.pth')

    # 定期打印进度
    if episode % 10 == 0:
        avg_return = np.mean(ddpg_return_list[-10:]) if len(ddpg_return_list) >= 10 else np.mean(ddpg_return_list)
        print(f"\nEpisode {episode}, Return: {episode_return:.2f}, "
              f"Avg Return (last 10): {avg_return:.2f}, "
              f"Noise sigma: {agent.sigma:.4f}, "
              f"Buffer size: {replay_buffer.size()}")

# ========== 可视化结果 ==========
plt.figure(figsize=(15, 10))

# 训练曲线
plt.subplot(2, 2, 1)
plt.plot(ddpg_return_list, alpha=0.6)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title(f'DDPG on {env_name} - Training Returns')
plt.grid(True, alpha=0.3)

# 移动平均
plt.subplot(2, 2, 2)
window_size = 10
mv_return = rl_utils.moving_average(ddpg_return_list, window_size)
plt.plot(mv_return, linewidth=2, color='red')
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title(f'DDPG on {env_name} - Moving Average (window={window_size})')
plt.grid(True, alpha=0.3)

# 损失曲线（如果有记录）
if hasattr(agent, 'critic_losses') and len(agent.critic_losses) > 0:
    plt.subplot(2, 2, 3)
    # 对损失进行平滑处理以便可视化
    critic_losses_smooth = np.convolve(agent.critic_losses, np.ones(100) / 100, mode='valid')
    plt.plot(critic_losses_smooth, alpha=0.6, label='Critic Loss (smoothed)')

    if len(agent.actor_losses) > 0:
        actor_losses_smooth = np.convolve(agent.actor_losses, np.ones(100) / 100, mode='valid')
        plt.plot(actor_losses_smooth, alpha=0.6, label='Actor Loss (smoothed)')

    plt.xlabel('Update Steps')
    plt.ylabel('Loss')
    plt.title('Training Losses (Smoothed)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # 对数尺度

# 最终评估
plt.subplot(2, 2, 4)
agent.sigma = 0  # 关闭探索进行评估
eval_returns = []
for _ in range(10):
    state, _ = env.reset()
    eval_return = 0
    while True:
        action = agent.take_action(state, evaluation=True)
        next_state, reward, terminated, truncated, _ = env.step(action)
        eval_return += reward
        state = next_state
        if terminated or truncated:
            break
    eval_returns.append(eval_return)

plt.bar(range(len(eval_returns)), eval_returns)
plt.axhline(y=np.mean(eval_returns), color='r', linestyle='--', label=f'Mean: {np.mean(eval_returns):.2f}')
plt.xlabel('Evaluation Episode')
plt.ylabel('Return')
plt.title(f'Final Evaluation (10 episodes)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'ddpg_results_{env_name}.png', dpi=150, bbox_inches='tight')
plt.show()

# ========== 输出统计信息 ==========
print(f"\n{'=' * 50}")
print(f"Training completed!")
print(f"{'=' * 50}")
print(f"Total episodes: {num_episodes}")
print(f"Total training steps: {agent.total_steps}")
print(f"Final 10 episodes average return: {np.mean(ddpg_return_list[-10:]):.2f}")
print(f"Final 50 episodes average return: {np.mean(ddpg_return_list[-50:]):.2f}")
print(f"Best episode return: {best_return:.2f}")
print(f"Average return over all episodes: {np.mean(ddpg_return_list):.2f}")
print(f"Standard deviation of returns: {np.std(ddpg_return_list):.2f}")

# 加载最佳模型并测试
print(f"\nLoading best model for final test...")
agent.load_model(f'best_ddpg_model_{env_name}.pth')

# 运行最终演示
print(f"\nRunning final demonstration...")
state, _ = env.reset()
total_reward = 0
steps = 0
positions = []

while True:
    action = agent.take_action(state, evaluation=True)
    next_state, reward, terminated, truncated, _ = env.step(action)
    total_reward += reward
    steps += 1
    positions.append(next_state[0])
    state = next_state

    if terminated or truncated or steps > 1000:
        break

print(f"Final test: Total reward = {total_reward:.2f}, Steps = {steps}")
print(f"Final position: {next_state[0]:.4f}, Max position reached: {max(positions):.4f}")

# 绘制位置轨迹
plt.figure(figsize=(10, 5))
plt.plot(positions)
plt.xlabel('Steps')
plt.ylabel('Position')
plt.title('Position during final test')
plt.grid(True)
plt.axhline(y=0.5, color='r', linestyle='--', label='Target position (0.5)')
plt.legend()
plt.savefig('final_test_position.png', dpi=150, bbox_inches='tight')
plt.show()

# 关闭环境
env.close()

print(f"\nModel saved as: best_ddpg_model_{env_name}.pth")