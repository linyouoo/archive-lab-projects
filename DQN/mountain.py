import random
import gymnasium as gym  # 修改导入
import numpy as np
import collections
from tqdm import tqdm
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.cuda.amp import autocast, GradScaler  # 导入半精度训练工具

# --- 设备配置 ---
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"正在使用设备: {device}")
if device.type == 'cuda':
    print(f"GPU 名称: {torch.cuda.get_device_name(0)}")


# 经验回放池
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        transitions = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*transitions)
        return np.array(state), action, reward, np.array(next_state), done

    def size(self):
        return len(self.buffer)


# Q网络
class Qnet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(Qnet, self).__init__()
        # 使用更高效的线性层实现，并启用 cuDNN 优化
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = torch.nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# DQN算法
class DQN:
    def __init__(self, state_dim, hidden_dim, action_dim, learning_rate, gamma,
                 epsilon_start, epsilon_end, epsilon_decay, target_update, device):
        self.action_dim = action_dim
        self.q_net = Qnet(state_dim, hidden_dim, self.action_dim).to(device)
        self.target_q_net = Qnet(state_dim, hidden_dim, self.action_dim).to(device)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=learning_rate)

        # 半精度训练的 GradScaler
        self.scaler = GradScaler() if device.type == 'cuda' else None

        self.gamma = gamma
        # Epsilon 衰减策略
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.target_update = target_update
        self.count = 0
        self.device = device

    def take_action(self, state):
        if np.random.random() < self.epsilon:
            action = np.random.randint(self.action_dim)
        else:
            state = torch.tensor([state], dtype=torch.float).to(self.device)
            action = self.q_net(state).argmax().item()
        # 衰减 epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        return action

    def update(self, transition_dict):
        states = torch.tensor(transition_dict['states'], dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions']).view(-1, 1).to(self.device)
        rewards = torch.tensor(transition_dict['rewards'], dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'], dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'], dtype=torch.float).view(-1, 1).to(self.device)

        # 使用半精度进行前向传播
        with autocast():
            q_values = self.q_net(states).gather(1, actions)
            max_next_q_values = self.target_q_net(next_states).max(1)[0].view(-1, 1)
            q_targets = rewards + self.gamma * max_next_q_values * (1 - dones)
            dqn_loss = torch.mean(F.mse_loss(q_values, q_targets))

        # 反向传播和优化
        self.optimizer.zero_grad()
        if self.scaler:
            self.scaler.scale(dqn_loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            dqn_loss.backward()
            self.optimizer.step()

        if self.count % self.target_update == 0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.count += 1


# 移动平均函数
def moving_average(a, window_size):
    cumulative_sum = np.cumsum(np.insert(a, 0, 0))
    middle = (cumulative_sum[window_size:] - cumulative_sum[:-window_size]) / window_size
    r = np.arange(1, window_size - 1, 2)
    begin = np.cumsum(a[:window_size - 1])[::2] / r
    end = (np.cumsum(a[:-window_size:-1])[::2] / r)[::-1]
    return np.concatenate((begin, middle, end))


# --- 优化的超参数 ---
lr = 1e-3
num_episodes = 1000
hidden_dim = 256
gamma = 0.99
# Epsilon 衰减策略
epsilon_start = 0.9
epsilon_end = 0.01
epsilon_decay = 0.995  # 每一步都衰减
target_update = 100
buffer_size = 100000
minimal_size = 1000
batch_size = 128  # 增大batch size

# 创建环境 (使用 Gymnasium)
env_name = 'MountainCar-v0'
env = gym.make(env_name)

# 种子设置 - 移除 env.seed(0)，在 reset 时设置
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
if device.type == 'cuda':
    torch.cuda.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    # 启用 cuDNN 自动优化
    torch.backends.cudnn.benchmark = True

# 初始化
replay_buffer = ReplayBuffer(buffer_size)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n
agent = DQN(state_dim, hidden_dim, action_dim, lr, gamma,
            epsilon_start, epsilon_end, epsilon_decay, target_update, device)

# 训练过程
return_list = []
# 使用 tqdm 包裹外层循环，总次数为 num_episodes
with tqdm(total=num_episodes, desc="Training") as pbar:
    for i_episode in range(num_episodes):
        episode_return = 0
        # 修改：reset 返回两个值，第二个是 info 字典
        state, _ = env.reset(seed=0)  # 在这里设置种子
        terminated = False
        truncated = False
        done = False

        while not done:
            action = agent.take_action(state)
            # 修改：step 返回 5 个值
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # --- 优化的奖励函数 ---
            # 原始奖励为 -1, 到达目标为 0。我们可以让它更具指导性。
            # 奖励 = 原始奖励 + 基于位置和速度的奖励
            position, velocity = next_state
            # 位置越靠右越好，速度越大越好
            shaped_reward = reward + 10.0 * (position - state[0])  # 位置变化奖励
            shaped_reward += 1.0 * abs(velocity)  # 速度奖励

            replay_buffer.add(state, action, shaped_reward, next_state, done)
            state = next_state
            episode_return += reward  # 记录原始奖励，以便评估

            if replay_buffer.size() > minimal_size:
                b_s, b_a, b_r, b_ns, b_d = replay_buffer.sample(batch_size)
                transition_dict = {
                    'states': b_s, 'actions': b_a,
                    'next_states': b_ns, 'rewards': b_r, 'dones': b_d
                }
                agent.update(transition_dict)

        return_list.append(episode_return)

        # 每10个episode更新一次进度条
        if (i_episode + 1) % 10 == 0:
            avg_return = np.mean(return_list[-10:])
            pbar.set_postfix({
                'episode': f'{i_episode + 1}/{num_episodes}',
                'avg_return': f'{avg_return:.3f}',
                'epsilon': f'{agent.epsilon:.3f}'
            })
        pbar.update(1)

# 绘制奖励曲线
episodes_list = list(range(len(return_list)))
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title(f'DQN on {env_name} - Raw Returns')

plt.subplot(1, 2, 2)
mv_return = moving_average(return_list, 20)
plt.plot(episodes_list, mv_return)
plt.xlabel('Episodes')
plt.ylabel('Moving Average Returns')
plt.title(f'DQN on {env_name} - Moving Average (window=20)')

plt.tight_layout()
plt.show()

# 测试训练效果
print("\n开始测试...")
env_test = gym.make(env_name, render_mode='human')
state, _ = env_test.reset()  # 修改：接收两个返回值
terminated = False
truncated = False
done = False
total_reward = 0
while not done:
    action = agent.take_action(state)
    # 修改：step 返回 5 个值
    next_state, reward, terminated, truncated, _ = env_test.step(action)
    done = terminated or truncated
    state = next_state
    total_reward += reward
    env_test.render()
print(f"测试总奖励: {total_reward}")
env_test.close()