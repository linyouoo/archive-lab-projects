import torch
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
import torch.nn.functional as F
import copy
from collections import deque
import time

def compute_advantage(gamma, lmbda, td_delta):
    td_delta = td_delta.detach().numpy()
    advantage_list = []
    advantage = 0.0
    for delta in td_delta[::-1]:
        advantage = gamma * lmbda * advantage + delta
        advantage_list.append(advantage)
    advantage_list.reverse()
    return torch.tensor(advantage_list, dtype=torch.float)

class PolicyNetContinuous(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(PolicyNetContinuous, self).__init__()
        # 使用更大的网络
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc_mu = torch.nn.Linear(hidden_dim, action_dim)
        self.fc_std = torch.nn.Linear(hidden_dim, action_dim)
        
        # 初始化参数
        torch.nn.init.xavier_uniform_(self.fc1.weight)
        torch.nn.init.xavier_uniform_(self.fc2.weight)
        torch.nn.init.xavier_uniform_(self.fc_mu.weight, gain=0.01)
        torch.nn.init.xavier_uniform_(self.fc_std.weight, gain=0.01)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        mu = torch.tanh(self.fc_mu(x))  # [-1, 1]
        std = F.softplus(self.fc_std(x)) + 1e-4
        return mu, std

class ValueNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim):
        super(ValueNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = torch.nn.Linear(hidden_dim, 1)
        
        torch.nn.init.xavier_uniform_(self.fc1.weight)
        torch.nn.init.xavier_uniform_(self.fc2.weight)
        torch.nn.init.xavier_uniform_(self.fc3.weight)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

class TRPOContinuous:
    def __init__(self, hidden_dim, state_space, action_space, lmbda,
                 kl_constraint, alpha, critic_lr, gamma, device,
                 max_grad_norm=0.5):
        state_dim = state_space.shape[0]
        action_dim = action_space.shape[0]
        
        self.actor = PolicyNetContinuous(state_dim, hidden_dim, action_dim).to(device)
        self.critic = ValueNet(state_dim, hidden_dim).to(device)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(),
                                                 lr=critic_lr)
        self.gamma = gamma
        self.lmbda = lmbda
        self.kl_constraint = kl_constraint
        self.alpha = alpha
        self.device = device
        self.max_grad_norm = max_grad_norm
        
        # 奖励归一化的统计量
        self.reward_mean = 0.0
        self.reward_std = 1.0
        self.reward_count = 0
        
        # 状态归一化的统计量
        self.state_mean = torch.zeros(state_dim, device=device)
        self.state_std = torch.ones(state_dim, device=device)
        self.state_count = 0

    def normalize_state(self, state):
        """状态归一化"""
        state = torch.tensor(state, dtype=torch.float32, device=self.device)
        if self.state_count > 0:
            state = (state - self.state_mean) / (self.state_std + 1e-8)
        return state

    def update_state_stats(self, states):
        """更新状态统计量"""
        batch_states = torch.tensor(states, dtype=torch.float32, device=self.device)
        
        batch_mean = batch_states.mean(dim=0)
        batch_std = batch_states.std(dim=0)
        
        if self.state_count == 0:
            self.state_mean = batch_mean
            self.state_std = batch_std
        else:
            # 指数移动平均更新统计量
            alpha = 0.01  # 学习率
            self.state_mean = (1 - alpha) * self.state_mean + alpha * batch_mean
            self.state_std = (1 - alpha) * self.state_std + alpha * batch_std
        
        self.state_count += len(states)

    def take_action(self, state):
        state_tensor = self.normalize_state(state).unsqueeze(0)
        mu, std = self.actor(state_tensor)
        action_dist = torch.distributions.Normal(mu, std)
        action = action_dist.sample()
        action = torch.clamp(action, -1.0, 1.0)
        return action.cpu().detach().numpy().flatten()

    def compute_shaped_reward(self, state, action, next_state, reward):
        """形状奖励函数，帮助学习"""
        # 基本的环境奖励
        base_reward = reward
        
        # 速度奖励：鼓励增加速度（绝对值）
        velocity = next_state[1]  # 第二个状态是速度
        velocity_reward = 0.1 * abs(velocity)
        
        # 位置奖励：鼓励向右移动
        position = next_state[0]  # 第一个状态是位置
        target_position = 0.45  # 目标位置
        position_reward = 0.5 * max(0, position + 1.2)  # 位置在[-1.2, 0.6]之间
        
        # 综合奖励
        shaped_reward = base_reward + velocity_reward + position_reward
        
        return shaped_reward

    def hessian_matrix_vector_product(self, states, old_action_dists, vector, damping=0.1):
        mu, std = self.actor(states)
        new_action_dists = torch.distributions.Normal(mu, std)
        kl = torch.mean(
            torch.distributions.kl.kl_divergence(old_action_dists, new_action_dists))
        
        kl_grad = torch.autograd.grad(kl, self.actor.parameters(), create_graph=True, retain_graph=True)
        kl_grad_vector = torch.cat([grad.view(-1) for grad in kl_grad])
        kl_grad_vector_product = torch.dot(kl_grad_vector, vector)
        
        grad2 = torch.autograd.grad(kl_grad_vector_product, self.actor.parameters(), retain_graph=True)
        grad2_vector = torch.cat([grad.contiguous().view(-1) for grad in grad2])
        
        return grad2_vector + damping * vector

    def conjugate_gradient(self, grad, states, old_action_dists, max_iter=20, tol=1e-10):
        x = torch.zeros_like(grad)
        r = grad.clone()
        p = grad.clone()
        rdotr = torch.dot(r, r)
        
        for i in range(max_iter):
            Hp = self.hessian_matrix_vector_product(states, old_action_dists, p)
            alpha = rdotr / (torch.dot(p, Hp) + 1e-8)
            x += alpha * p
            r -= alpha * Hp
            new_rdotr = torch.dot(r, r)
            
            if new_rdotr < tol:
                break
                
            beta = new_rdotr / (rdotr + 1e-8)
            p = r + beta * p
            rdotr = new_rdotr
        
        return x

    def compute_surrogate_obj(self, states, actions, advantage, old_log_probs, actor):
        mu, std = actor(states)
        action_dists = torch.distributions.Normal(mu, std)
        log_probs = action_dists.log_prob(actions).sum(dim=1, keepdim=True)
        ratio = torch.exp(log_probs - old_log_probs)
        
        # 添加熵正则化项
        entropy = action_dists.entropy().mean()
        entropy_bonus = 0.01 * entropy
        
        return torch.mean(ratio * advantage) + entropy_bonus

    def line_search(self, states, actions, advantage, old_log_probs, old_action_dists, max_vec):
        old_para = torch.nn.utils.convert_parameters.parameters_to_vector(self.actor.parameters())
        old_obj = self.compute_surrogate_obj(states, actions, advantage, old_log_probs, self.actor)
        
        best_para = old_para
        best_obj = old_obj
        
        for i in range(15):
            coef = self.alpha**i
            new_para = old_para + coef * max_vec
            
            new_actor = copy.deepcopy(self.actor)
            torch.nn.utils.convert_parameters.vector_to_parameters(new_para, new_actor.parameters())
            
            mu, std = new_actor(states)
            new_action_dists = torch.distributions.Normal(mu, std)
            kl_div = torch.mean(
                torch.distributions.kl.kl_divergence(old_action_dists, new_action_dists))
            
            new_obj = self.compute_surrogate_obj(states, actions, advantage, old_log_probs, new_actor)
            
            if new_obj > best_obj and kl_div < self.kl_constraint:
                best_para = new_para
                best_obj = new_obj
        
        return best_para

    def policy_learn(self, states, actions, old_action_dists, old_log_probs, advantage):
        # 计算目标函数梯度
        surrogate_obj = self.compute_surrogate_obj(states, actions, advantage,
                                                  old_log_probs, self.actor)
        grads = torch.autograd.grad(surrogate_obj, self.actor.parameters(), 
                                   create_graph=True, retain_graph=True)
        obj_grad = torch.cat([grad.view(-1) for grad in grads]).detach()
        
        # 共轭梯度法求解自然梯度
        descent_direction = self.conjugate_gradient(obj_grad, states, old_action_dists)
        
        # 计算最大步长
        Hd = self.hessian_matrix_vector_product(states, old_action_dists, descent_direction)
        max_coef = torch.sqrt(2 * self.kl_constraint / (torch.dot(descent_direction, Hd) + 1e-8))
        
        # 线性搜索
        new_para = self.line_search(states, actions, advantage, old_log_probs,
                                   old_action_dists, descent_direction * max_coef)
        
        # 更新参数
        torch.nn.utils.convert_parameters.vector_to_parameters(new_para, self.actor.parameters())

    def update(self, transition_dict):
        states = np.array(transition_dict['states'])
        actions = np.array(transition_dict['actions'])
        next_states = np.array(transition_dict['next_states'])
        rewards = np.array(transition_dict['rewards'])
        dones = np.array(transition_dict['dones'])
        
        # 应用形状奖励
        shaped_rewards = []
        for i in range(len(states)):
            shaped_reward = self.compute_shaped_reward(
                states[i], actions[i], next_states[i], rewards[i])
            shaped_rewards.append(shaped_reward)
        
        shaped_rewards = np.array(shaped_rewards)
        
        # 更新状态统计量
        self.update_state_stats(states)
        
        # 转换为tensor
        states_tensor = torch.tensor(states, dtype=torch.float32, device=self.device)
        states_tensor = (states_tensor - self.state_mean) / (self.state_std + 1e-8)
        
        actions_tensor = torch.tensor(actions, dtype=torch.float32, device=self.device).view(-1, 1)
        rewards_tensor = torch.tensor(shaped_rewards, dtype=torch.float32, device=self.device).view(-1, 1)
        next_states_tensor = torch.tensor(next_states, dtype=torch.float32, device=self.device)
        next_states_tensor = (next_states_tensor - self.state_mean) / (self.state_std + 1e-8)
        dones_tensor = torch.tensor(dones, dtype=torch.float32, device=self.device).view(-1, 1)
        
        # 更新critic
        with torch.no_grad():
            next_values = self.critic(next_states_tensor)
        td_target = rewards_tensor + self.gamma * next_values * (1 - dones_tensor)
        
        values = self.critic(states_tensor)
        td_delta = td_target - values
        advantage = compute_advantage(self.gamma, self.lmbda, td_delta.cpu()).to(self.device)
        
        # 归一化优势函数
        if advantage.std() > 0:
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        
        # 保存旧的分布
        mu, std = self.actor(states_tensor)
        old_action_dists = torch.distributions.Normal(mu.detach(), std.detach())
        old_log_probs = old_action_dists.log_prob(actions_tensor).sum(dim=1, keepdim=True)
        
        # 更新critic
        critic_loss = F.mse_loss(values, td_target.detach())
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optimizer.step()
        
        # 更新actor
        self.policy_learn(states_tensor, actions_tensor, old_action_dists, 
                         old_log_probs, advantage)

def train_on_policy_agent(env, agent, num_episodes, max_steps=1000):
    return_list = []
    recent_returns = deque(maxlen=100)
    best_return = -float('inf')
    
    for i_episode in range(num_episodes):
        state, _ = env.reset()
        episode_return = 0
        transition_dict = {
            'states': [],
            'actions': [],
            'next_states': [],
            'rewards': [],
            'dones': []
        }
        
        step = 0
        while step < max_steps:
            action = agent.take_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            transition_dict['states'].append(state)
            transition_dict['actions'].append(action)
            transition_dict['next_states'].append(next_state)
            transition_dict['rewards'].append(reward)
            transition_dict['dones'].append(done)
            
            state = next_state
            episode_return += reward
            step += 1
            
            if done:
                break
        
        # 更新策略
        agent.update(transition_dict)
        
        return_list.append(episode_return)
        recent_returns.append(episode_return)
        
        # 打印训练进度
        if (i_episode + 1) % 10 == 0:
            avg_return = np.mean(recent_returns)
            print(f'Episode {i_episode + 1}, '
                  f'Return: {episode_return:.2f}, '
                  f'Avg Return (last 100): {avg_return:.2f}')
            
            # 保存最佳模型
            if avg_return > best_return:
                best_return = avg_return
                torch.save(agent.actor.state_dict(), 'best_actor.pth')
                torch.save(agent.critic.state_dict(), 'best_critic.pth')
        
        # 早期停止
        if i_episode > 100 and np.mean(return_list[-50:]) >= 90:
            print(f"Early stopping at episode {i_episode + 1}")
            break
    
    return return_list

# 设置参数
num_episodes = 1000
hidden_dim = 256  # 增大网络
gamma = 0.99
lmbda = 0.95
critic_lr = 3e-4  # 降低学习率
kl_constraint = 0.01  # 增大KL约束
alpha = 0.5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {device}")

# 创建环境
env_name = 'MountainCarContinuous-v0'
env = gym.make(env_name, render_mode=None)

# 设置种子
seed = 42
env.reset(seed=seed)
torch.manual_seed(seed)
np.random.seed(seed)

# 创建智能体
agent = TRPOContinuous(
    hidden_dim=hidden_dim,
    state_space=env.observation_space,
    action_space=env.action_space,
    lmbda=lmbda,
    kl_constraint=kl_constraint,
    alpha=alpha,
    critic_lr=critic_lr,
    gamma=gamma,
    device=device,
    max_grad_norm=0.5
)

# 训练
print("开始训练 MountainCarContinuous-v0...")
start_time = time.time()
return_list = train_on_policy_agent(env, agent, num_episodes)
end_time = time.time()
print(f"训练时间: {end_time - start_time:.2f} 秒")

# 绘制结果
plt.figure(figsize=(14, 5))

# 原始回报
plt.subplot(1, 2, 1)
plt.plot(return_list, alpha=0.6, label='Raw Returns')
plt.xlabel('Episode')
plt.ylabel('Return')
plt.title('Training Returns')
plt.legend()
plt.grid(True, alpha=0.3)

# 滑动平均回报
plt.subplot(1, 2, 2)
window_size = 50
if len(return_list) >= window_size:
    moving_avg = []
    for i in range(len(return_list)):
        if i < window_size:
            moving_avg.append(np.mean(return_list[:i+1]))
        else:
            moving_avg.append(np.mean(return_list[i-window_size+1:i+1]))
    
    plt.plot(moving_avg, 'r-', linewidth=2, label=f'Moving Avg (window={window_size})')
    plt.xlabel('Episode')
    plt.ylabel('Average Return')
    plt.title('Smoothed Training Progress')
    plt.legend()
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('trpo_mountaincar_training.png', dpi=100)
plt.show()

# 测试最佳模型
print("\n加载最佳模型进行测试...")
agent.actor.load_state_dict(torch.load('best_actor.pth', map_location=device))
agent.critic.load_state_dict(torch.load('best_critic.pth', map_location=device))

# 可视化测试
test_env = gym.make(env_name, render_mode='human')
test_returns = []

for i in range(5):
    state, _ = test_env.reset()
    episode_return = 0
    step = 0
    
    while step < 1000:
        action = agent.take_action(state)
        next_state, reward, terminated, truncated, _ = test_env.step(action)
        episode_return += reward
        state = next_state
        step += 1
        
        if terminated or truncated:
            break
    
    test_returns.append(episode_return)
    print(f'Test Episode {i+1}, Return: {episode_return:.2f}')

test_env.close()

print(f"\n平均测试回报: {np.mean(test_returns):.2f} ± {np.std(test_returns):.2f}")
print("训练完成!")