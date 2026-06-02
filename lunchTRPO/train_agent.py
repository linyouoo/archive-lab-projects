"""
Lunar Lander强化学习训练脚本（使用TRPO算法）
修复"I/O operation on closed file"错误
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import os
import subprocess  # 添加subprocess模块
import sys
from stable_baselines3 import PPO  # 保留PPO作为备选

# 全局变量，在模块级别定义
TRPO_AVAILABLE = False
try:
    from sb3_contrib import TRPO  # 尝试导入TRPO
    TRPO_AVAILABLE = True
except ImportError:
    print("警告: sb3_contrib未安装，无法使用TRPO算法，将使用PPO作为备选")

from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList, BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
import multiprocessing as mp
import json
import glob
import csv
import time  # 添加time模块，因为FixedMonitor中使用了time.time()


# 设置随机种子以确保可重复性
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    os.environ['PYTHONHASHSEED'] = str(seed)


# 过滤警告
warnings.filterwarnings('ignore')


def safe_get_episode_infos(ep_info_buffer, max_count=None):
    """
    安全地从ep_info_buffer中提取回合信息
    """
    rewards = []

    try:
        if ep_info_buffer is None or (hasattr(ep_info_buffer, '__len__') and len(ep_info_buffer) == 0):
            return rewards

        if hasattr(ep_info_buffer, 'deque'):
            ep_infos = list(ep_info_buffer.deque)
        elif hasattr(ep_info_buffer, 'values'):
            values = list(ep_info_buffer.values())
            ep_infos = values
        elif isinstance(ep_info_buffer, (list, np.ndarray)):
            ep_infos = ep_info_buffer
        elif hasattr(ep_info_buffer, '__iter__'):
            ep_infos = list(ep_info_buffer)
        else:
            ep_infos = [ep_info_buffer]

        if max_count is not None and max_count > 0:
            ep_infos = ep_infos[-max_count:]

        for ep_info in ep_infos:
            if ep_info is None:
                continue

            if isinstance(ep_info, dict):
                if 'r' in ep_info:
                    rewards.append(float(ep_info['r']))
                elif 'reward' in ep_info:
                    rewards.append(float(ep_info['reward']))
                elif 'episode' in ep_info and 'r' in ep_info['episode']:
                    rewards.append(float(ep_info['episode']['r']))
            elif hasattr(ep_info, 'r'):
                rewards.append(float(ep_info.r))
            elif hasattr(ep_info, 'reward'):
                rewards.append(float(ep_info.reward))
            elif isinstance(ep_info, (int, float, np.number)):
                rewards.append(float(ep_info))
            elif hasattr(ep_info, '__getitem__'):
                try:
                    rewards.append(float(ep_info[0]))
                except:
                    continue
            elif hasattr(ep_info, 'episode'):
                try:
                    if hasattr(ep_info.episode, 'r'):
                        rewards.append(float(ep_info.episode.r))
                    elif hasattr(ep_info.episode, 'reward'):
                        rewards.append(float(ep_info.episode.reward))
                except:
                    continue

    except Exception as e:
        pass

    return rewards


# GPU检查函数
def check_gpu():
    """检查GPU可用性和相关信息"""
    print("=" * 60)
    print("GPU状态检查")
    print("=" * 60)

    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f"发现 {gpu_count} 个GPU设备:")

        for i in range(gpu_count):
            device_name = torch.cuda.get_device_name(i)
            memory_total = torch.cuda.get_device_properties(i).total_memory / 1e9  # GB
            print(f"  GPU {i}: {device_name} ({memory_total:.1f} GB)")

        current_device = torch.cuda.current_device()
        print(f"\n当前使用的GPU: {torch.cuda.get_device_name(current_device)}")

        print(f"PyTorch版本: {torch.__version__}")
        print(f"CUDA可用: {torch.cuda.is_available()}")

        return True
    else:
        print("警告: 未发现GPU设备，将使用CPU训练")
        return False


def find_latest_model(models_dir="models"):
    """查找最新的模型目录"""
    model_dirs = glob.glob(os.path.join(models_dir, "lunar_lander_*"))
    if not model_dirs:
        return None

    model_dirs.sort(key=os.path.getmtime, reverse=True)

    for model_dir in model_dirs:
        best_model_path = os.path.join(model_dir, "best_model", "best_model.zip")
        if os.path.exists(best_model_path):
            return best_model_path

    for model_dir in model_dirs:
        final_model_path = os.path.join(model_dir, "final_model.zip")
        if os.path.exists(final_model_path):
            return final_model_path

    for model_dir in model_dirs:
        checkpoint_dir = os.path.join(model_dir, "checkpoints")
        if os.path.exists(checkpoint_dir):
            checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "lunar_lander_*.zip"))
            if checkpoint_files:
                checkpoint_files.sort(key=os.path.getmtime, reverse=True)
                return checkpoint_files[0]

    return None


# 修复的监控器包装器
class FixedMonitor(Monitor):
    """修复的Monitor类，避免文件关闭问题"""

    def __init__(self, env, filename=None, override_existing=True):
        super().__init__(env, filename, override_existing)
        self._closed = False

    def step(self, action):
        try:
            observation, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            self.rewards.append(reward)

            if done:
                ep_rew = sum(self.rewards)
                eplen = len(self.rewards)
                ep_info = {"r": round(ep_rew, 6), "l": eplen, "t": round(time.time() - self.t_start, 6)}
                for key in self.info_keywords:
                    ep_info[key] = info[key]
                self.episode_returns.append(ep_rew)
                self.episode_lengths.append(eplen)
                self.episode_times.append(time.time() - self.t_start)
                ep_info.update(self.current_reset_info)
                if self.results_writer:
                    self.results_writer.write_row(ep_info)
                info["episode"] = ep_info
                self.rewards = []
                self.t_start = time.time()
                self.current_reset_info = {}
            return observation, reward, terminated, truncated, info
        except Exception as e:
            if "I/O operation on closed file" in str(e):
                # 重新初始化监控器
                self.close()
                self.__init__(self.env, self.filename)
                # 重新执行步骤
                return self.step(action)
            else:
                raise


# 性能优化回调
class PerformanceOptimizationCallback(BaseCallback):
    def __init__(self, check_freq=5000, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.rewards_history = []
        self.success_rate_history = []
        self.reward_std_history = []

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            rewards = safe_get_episode_infos(self.model.ep_info_buffer, max_count=20)

            if rewards and len(rewards) > 5:
                mean_reward = np.mean(rewards)
                reward_std = np.std(rewards)
                success_rate = sum(1 for r in rewards if r > 200) / len(rewards) * 100

                self.rewards_history.append(mean_reward)
                self.success_rate_history.append(success_rate)
                self.reward_std_history.append(reward_std)

                print(f"\n性能分析 (最近{len(rewards)}回合):")
                print(f"  平均奖励: {mean_reward:.1f} (±{reward_std:.1f})")
                print(f"  成功率: {success_rate:.1f}%")

                # TRPO可能没有ent_coef属性，需要检查
                if hasattr(self.model, 'ent_coef'):
                    print(f"  当前探索率: {self.model.ent_coef:.4f}")
                if hasattr(self.model, 'learning_rate'):
                    print(f"  当前学习率: {self.model.learning_rate:.6f}")

                if len(self.rewards_history) > 5:
                    recent_improvement = np.mean(self.rewards_history[-5:]) - np.mean(self.rewards_history[-10:-5])

                    if reward_std > 80:
                        if hasattr(self.model, 'ent_coef'):
                            new_ent_coef = max(0.0005, self.model.ent_coef * 0.7)
                            print(f"  奖励方差过大，减小探索率: {self.model.ent_coef:.4f} -> {new_ent_coef:.4f}")
                            self.model.ent_coef = new_ent_coef

                    if success_rate > 75 and recent_improvement < 5:
                        if hasattr(self.model, 'learning_rate'):
                            new_lr = max(1e-5, self.model.learning_rate * 0.95)
                            print(f"  收敛良好，减小学习率: {self.model.learning_rate:.6f} -> {new_lr:.6f}")
                            self.model.learning_rate = new_lr

        return True


# 进度回调类
class ProgressCallback(BaseCallback):
    def __init__(self, check_freq=1000, verbose=1):
        super(ProgressCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.best_reward = -np.inf
        self.best_success_rate = 0
        self.training_start_time = None
        self.is_continued_training = False

    def _on_training_start(self):
        self.training_start_time = datetime.now()
        if self.is_continued_training:
            print(f"\n继续训练开始时间: {self.training_start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        else:
            print(f"\n训练开始时间: {self.training_start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            rewards = safe_get_episode_infos(self.model.ep_info_buffer)

            if rewards:
                mean_reward = np.mean(rewards)
                success_rate = sum(1 for r in rewards if r > 200) / len(rewards) * 100
                std_reward = np.std(rewards)

                current_time = datetime.now()
                elapsed_time = (current_time - self.training_start_time).total_seconds()
                steps_per_sec = self.num_timesteps / elapsed_time if elapsed_time > 0 else 0

                print(f"Step {self.num_timesteps:,}: "
                      f"奖励 = {mean_reward:7.1f} (±{std_reward:.1f}), "
                      f"成功率 = {success_rate:5.1f}%, "
                      f"速度 = {steps_per_sec:.1f}步/秒")

                performance_score = success_rate * 0.6 + mean_reward * 0.4
                best_score = self.best_success_rate * 0.6 + self.best_reward * 0.4

                if performance_score > best_score:
                    self.best_reward = mean_reward
                    self.best_success_rate = success_rate
                    save_path = f"{self.model.logger.dir}/best_model_progress"
                    self.model.save(save_path)
                    if self.verbose > 0:
                        print(f"  保存最佳模型到: {save_path} (成功率: {success_rate:.1f}%, 奖励: {mean_reward:.1f})")
        return True

    def _on_training_end(self):
        training_end_time = datetime.now()
        if self.training_start_time:
            total_time = (training_end_time - self.training_start_time).total_seconds()
            if self.is_continued_training:
                print(f"\n继续训练结束时间: {training_end_time.strftime('%Y-%m-%d %H:%M:%S')}")
            else:
                print(f"\n训练结束时间: {training_end_time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"本阶段训练时间: {total_time:.1f} 秒 ({total_time / 60:.1f} 分钟)")

            avg_speed = self.num_timesteps / total_time if total_time > 0 else 0
            print(f"本阶段训练速度: {avg_speed:.1f} 步/秒")
            print(f"最佳成功率: {self.best_success_rate:.1f}%, 最佳奖励: {self.best_reward:.2f}")


# 燃料效率优化奖励包装器
class FuelEfficientRewardShapingWrapper(gym.Wrapper):
    def __init__(self, env, fuel_efficiency_weight=0.8):
        super().__init__(env)
        self.steps = 0
        self.fuel_consumed = 0
        self.consecutive_main_engine = 0
        self.fuel_efficiency_weight = fuel_efficiency_weight
        self.total_main_engine_uses = 0
        self.total_side_engine_uses = 0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.steps += 1

        shaped_reward = reward

        # 燃料效率优化
        if action == 2:  # 主引擎
            self.fuel_consumed += 1
            self.total_main_engine_uses += 1
            self.consecutive_main_engine += 1

            fuel_penalty = 0.005 * self.fuel_efficiency_weight
            shaped_reward -= fuel_penalty

            if self.consecutive_main_engine > 15:
                penalty = 0.01 * (self.consecutive_main_engine - 15) * self.fuel_efficiency_weight
                shaped_reward -= penalty

            vy = obs[3]
            if vy > -0.4:
                shaped_reward -= 0.002 * self.fuel_efficiency_weight
            elif vy < -1.5:
                shaped_reward += 0.001

        elif action == 1 or action == 3:  # 侧引擎
            self.total_side_engine_uses += 1
            self.consecutive_main_engine = 0

            shaped_reward += 0.001 * self.fuel_efficiency_weight

            x = obs[0]
            vx = obs[2]
            if abs(x) > 0.2 and x * vx < 0:
                shaped_reward += 0.002 * self.fuel_efficiency_weight
        else:  # 无动作
            self.consecutive_main_engine = 0

            y = obs[1]
            vy = obs[3]
            if y > 0.3 and abs(vy) < 0.5:
                shaped_reward += 0.001

        # 着陆精度奖励
        x, y = obs[0], obs[1]
        distance_to_center = abs(x)

        if terminated and reward > 100:
            accuracy_bonus = (1.0 - min(distance_to_center, 0.5) * 2) * 15
            shaped_reward += accuracy_bonus

            fuel_efficiency = max(0, 120 - self.fuel_consumed) / 120 * 25
            shaped_reward += fuel_efficiency * self.fuel_efficiency_weight

            vy_final = obs[3]
            if abs(vy_final) < 0.3:
                shaped_reward += 5.0

        # 速度控制奖励
        vx, vy = obs[2], obs[3]
        horizontal_speed = abs(vx)
        vertical_speed = abs(vy)

        if -1.2 < vy < -0.3:
            speed_bonus = 0.02 * (1.0 - min(abs(vy + 0.75), 0.45) / 0.45)
            shaped_reward += speed_bonus

        if horizontal_speed < 0.8:
            stability_bonus = 0.01 * (0.8 - horizontal_speed) / 0.8
            shaped_reward += stability_bonus

        angle = obs[4]
        if abs(angle) < 0.15:
            shaped_reward += 0.02

        if not terminated and not truncated:
            shaped_reward += 0.005

        shaped_reward = max(min(shaped_reward, 50.0), -50.0)

        info['fuel_consumed'] = self.fuel_consumed
        info['main_engine_uses'] = self.total_main_engine_uses
        info['side_engine_uses'] = self.total_side_engine_uses

        return obs, shaped_reward, terminated, truncated, info

    def reset(self, **kwargs):
        self.steps = 0
        self.fuel_consumed = 0
        self.consecutive_main_engine = 0
        self.total_main_engine_uses = 0
        self.total_side_engine_uses = 0
        return self.env.reset(**kwargs)


# 课程学习环境包装器
class CurriculumWrapper(gym.Wrapper):
    def __init__(self, env, difficulty=0.0, enable_wind=False):
        super().__init__(env)
        self.difficulty = difficulty
        self.enable_wind = enable_wind
        self.wind_power = difficulty * 12.0
        self.turbulence_power = difficulty * 1.2
        self.initial_random_range = 0.15

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        if self.difficulty > 0.2:
            if hasattr(self.env, 'set_random_start'):
                random_range = self.initial_random_range * (1 + self.difficulty)
                self.env.set_random_start(random_range)

        if self.enable_wind and self.difficulty > 0.4:
            if hasattr(self.env, 'enable_wind'):
                self.env.enable_wind = True
                if hasattr(self.env, 'wind_power'):
                    self.env.wind_power = self.wind_power
                if hasattr(self.env, 'turbulence_power'):
                    self.env.turbulence_power = self.turbulence_power

        return obs, info

    def update_difficulty(self, new_difficulty, enable_wind=False):
        self.difficulty = min(max(new_difficulty, 0.0), 1.0)
        self.enable_wind = enable_wind
        self.wind_power = self.difficulty * 12.0
        self.turbulence_power = self.difficulty * 1.2


# 训练历史回调
class TrainingHistoryCallback(BaseCallback):
    def __init__(self, save_dir, check_freq=1000, verbose=0):
        super().__init__(verbose)
        self.save_dir = save_dir
        self.rewards = []
        self.success_rates = []
        self.steps = []
        self.fuel_efficiencies = []
        self.check_freq = check_freq
        os.makedirs(save_dir, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            rewards = safe_get_episode_infos(self.model.ep_info_buffer)

            if rewards:
                mean_reward = np.mean(rewards)
                success_rate = sum(1 for r in rewards if r > 200) / len(rewards) * 100

                self.rewards.append(mean_reward)
                self.success_rates.append(success_rate)
                self.steps.append(self.num_timesteps)

                if len(self.rewards) % 10 == 0:
                    self.save_history()
        return True

    def save_history(self):
        """保存训练历史"""
        history_data = {
            'steps': self.steps,
            'rewards': self.rewards,
            'success_rates': self.success_rates,
            'fuel_efficiencies': self.fuel_efficiencies,
            'timestamps': [datetime.now().strftime("%Y-%m-%d %H:%M:%S")] * len(self.steps)
        }
        history_path = os.path.join(self.save_dir, "training_history.npz")
        np.savez(history_path, **history_data)

    def _on_training_end(self):
        """训练结束时保存最终历史"""
        self.save_history()


# 修复的EvalCallback，避免使用已关闭的环境
class FixedEvalCallback(EvalCallback):
    def __init__(self, eval_env, **kwargs):
        super().__init__(eval_env, **kwargs)
        self._eval_env_original = eval_env

    def _on_step(self) -> bool:
        # 在每次评估前检查环境是否关闭
        if self.eval_env is None or (hasattr(self.eval_env, 'closed') and self.eval_env.closed):
            # 重新创建评估环境
            print("评估环境已关闭，重新创建...")
            self.eval_env = self._eval_env_original

        return super()._on_step()


class LunarLanderTrainingGPU:
    def __init__(self, seed=42, use_gpu=True, use_multiprocessing=None,
                 continue_from_model=None, continue_timesteps=0,
                 algorithm='trpo'):  # 添加算法选择参数
        set_seed(seed)
        self.seed = seed
        self.use_gpu = use_gpu and check_gpu()
        self.continue_from_model = continue_from_model
        self.continue_timesteps = continue_timesteps
        self.is_continued_training = continue_from_model is not None
        self.algorithm = algorithm.lower()  # 存储算法类型

        if use_multiprocessing is None:
            self.use_multiprocessing = False
        else:
            self.use_multiprocessing = use_multiprocessing

        if self.use_gpu:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device("cpu")

        print(f"\n使用的设备: {self.device}")
        print(f"使用算法: {self.algorithm.upper()}")
        print(f"使用多进程: {self.use_multiprocessing}")

        if self.is_continued_training:
            print(f"从已有模型继续训练: {self.continue_from_model}")
            print(f"已有模型训练步数: {self.continue_timesteps:,}")

        if self.use_gpu:
            torch.set_float32_matmul_precision('high')
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                memory_allocated = torch.cuda.memory_allocated() / 1e9
                memory_cached = torch.cuda.memory_reserved() / 1e9
                print(f"GPU内存: 已分配 {memory_allocated:.2f} GB, 缓存 {memory_cached:.2f} GB")

        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = f"logs/lunar_lander_{self.algorithm}_{self.timestamp}"
        self.model_dir = f"models/lunar_lander_{self.algorithm}_{self.timestamp}"

        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)

        # 使用单环境避免问题
        self.num_envs = 1

        if self.is_continued_training:
            self.total_timesteps = 500000
        else:
            self.total_timesteps = 1000000

        # 创建环境但不设置监控器（在训练时动态设置）
        self.env = self._create_base_environment()

        print("\n" + "=" * 70)
        if self.is_continued_training:
            print(f"LUNAR LANDER {self.algorithm.upper()}算法继续训练环境初始化完成")
        else:
            print(f"LUNAR LANDER {self.algorithm.upper()}算法训练环境初始化完成")
        print("=" * 70)
        print(f"日志目录: {self.log_dir}")
        print(f"模型目录: {self.model_dir}")
        print(f"并行环境数: {self.num_envs}")
        print(f"总训练步数: {self.total_timesteps:,}")
        print(f"使用设备: {self.device}")
        print(f"操作系统: {sys.platform}")
        print("=" * 70)

    def _create_base_environment(self):
        """创建基础环境（不带监控器）"""
        def make_env():
            env = gym.make(
                'LunarLander-v2',
                render_mode='rgb_array',
                continuous=False,
                enable_wind=False,
                wind_power=0.0,
                turbulence_power=0.0
            )

            env = FuelEfficientRewardShapingWrapper(env, fuel_efficiency_weight=0.8)
            env = CurriculumWrapper(env, difficulty=0.0, enable_wind=False)
            return env

        return DummyVecEnv([make_env])

    def _create_training_environment(self, fuel_efficiency_weight=0.8):
        """创建训练环境（带监控器）"""
        def make_env():
            env = gym.make(
                'LunarLander-v2',
                render_mode='rgb_array',
                continuous=False,
                enable_wind=False,
                wind_power=0.0,
                turbulence_power=0.0
            )

            env = FuelEfficientRewardShapingWrapper(env, fuel_efficiency_weight=fuel_efficiency_weight)
            env = CurriculumWrapper(env, difficulty=0.0, enable_wind=False)

            # 使用标准Monitor
            monitor_filename = os.path.join(self.log_dir, "monitor.csv")
            env = Monitor(env, filename=monitor_filename, override_existing=True)
            return env

        return DummyVecEnv([make_env])

    def create_agent(self, learning_rate=0.00025, n_steps=1024, batch_size=256):
        if self.is_continued_training and os.path.exists(self.continue_from_model):
            print(f"\n从已有模型加载: {self.continue_from_model}")

            device_str = "cuda" if self.use_gpu and torch.cuda.is_available() else "cpu"

            try:
                # 创建训练环境
                train_env = self._create_training_environment()

                # 根据算法类型加载模型
                if self.algorithm == 'trpo' and TRPO_AVAILABLE:
                    model = TRPO.load(
                        self.continue_from_model,
                        env=train_env,
                        tensorboard_log=self.log_dir,
                        device=device_str,
                        verbose=1
                    )
                else:
                    model = PPO.load(
                        self.continue_from_model,
                        env=train_env,
                        tensorboard_log=self.log_dir,
                        device=device_str,
                        verbose=1
                    )

                print(f"{self.algorithm.upper()}模型加载成功!")
                print(f"模型已训练步数: {model.num_timesteps:,}")

                total_env_steps = n_steps * self.num_envs
                if batch_size > total_env_steps:
                    print(f"调整batch_size: {batch_size} -> {total_env_steps}")
                    batch_size = total_env_steps

                # 设置模型参数
                if hasattr(model, 'learning_rate'):
                    model.learning_rate = learning_rate
                model.n_steps = n_steps

                if hasattr(model, 'batch_size'):
                    model.batch_size = batch_size

                # TRPO不支持n_epochs参数
                if self.algorithm != 'trpo' and hasattr(model, 'n_epochs'):
                    model.n_epochs = 10

                model.gamma = 0.999

                if hasattr(model, 'gae_lambda'):
                    model.gae_lambda = 0.98

                if hasattr(model, 'clip_range'):
                    model.clip_range = 0.2

                if hasattr(model, 'ent_coef'):
                    model.ent_coef = 0.001

                if hasattr(model, 'vf_coef'):
                    model.vf_coef = 0.7

                if hasattr(model, 'max_grad_norm'):
                    model.max_grad_norm = 0.5

                total_params = sum(p.numel() for p in model.policy.parameters())
                print(f"总参数数量: {total_params:,}")

                self.env = train_env
                return model

            except Exception as e:
                print(f"加载模型失败: {e}")
                print("将创建新的智能体...")
                self.is_continued_training = False
                self.continue_timesteps = 0

        # 创建新的智能体
        print(f"\n创建新的{self.algorithm.upper()}智能体...")

        device_str = "cuda" if self.use_gpu and torch.cuda.is_available() else "cpu"

        # 创建训练环境
        train_env = self._create_training_environment()
        self.env = train_env

        total_env_steps = n_steps * self.num_envs
        if batch_size > total_env_steps:
            print(f"调整batch_size: {batch_size} -> {total_env_steps}")
            batch_size = total_env_steps

        if total_env_steps % batch_size != 0:
            for bs in [batch_size, batch_size // 2, batch_size // 4, 128, 64]:
                if total_env_steps % bs == 0:
                    batch_size = bs
                    print(f"调整batch_size为能整除的值: {batch_size}")
                    break

        print(f"训练参数: n_steps={n_steps}, num_envs={self.num_envs}, batch_size={batch_size}")

        try:
            policy_kwargs = dict(
                net_arch=dict(
                    pi=[256, 128, 64],
                    vf=[256, 128, 64]
                ),
                activation_fn=nn.Tanh,
                ortho_init=True,
                log_std_init=-1.0,
                optimizer_class=torch.optim.AdamW,
                optimizer_kwargs=dict(
                    eps=1e-8,
                    weight_decay=1e-4,
                    betas=(0.9, 0.999)
                )
            )

            # 根据算法类型创建模型
            if self.algorithm == 'trpo' and TRPO_AVAILABLE:
                # TRPO特有参数设置（根据sb3_contrib文档）
                model = TRPO(
                    policy='MlpPolicy',
                    env=train_env,
                    learning_rate=learning_rate,
                    n_steps=n_steps,
                    batch_size=batch_size,
                    gamma=0.999,
                    cg_max_steps=25,  # TRPO特有参数：共轭梯度最大步数
                    cg_damping=0.1,   # TRPO特有参数：共轭梯度阻尼
                    line_search_shrinking_factor=0.8,  # TRPO特有参数：线搜索收缩因子
                    line_search_max_iter=10,  # TRPO特有参数：线搜索最大迭代次数
                    normalize_advantage=True,
                    target_kl=0.01,  # TRPO特有参数：目标KL散度
                    # TRPO不支持以下参数，需要移除或设为None
                    # n_epochs=10,  # TRPO不支持
                    # gae_lambda=0.98,  # TRPO可能不支持或默认不同
                    # clip_range=0.2,  # TRPO不支持
                    # ent_coef=0.001,  # TRPO可能不支持
                    # vf_coef=0.7,  # TRPO可能不支持
                    # max_grad_norm=0.5,  # TRPO可能不支持
                    policy_kwargs=policy_kwargs,
                    tensorboard_log=self.log_dir,
                    device=device_str,
                    verbose=1
                )
            else:
                if self.algorithm == 'trpo' and not TRPO_AVAILABLE:
                    print("警告: TRPO不可用，将使用PPO算法")

                # PPO参数设置
                model = PPO(
                    policy='MlpPolicy',
                    env=train_env,
                    learning_rate=learning_rate,
                    n_steps=n_steps,
                    batch_size=batch_size,
                    n_epochs=10,
                    gamma=0.999,
                    gae_lambda=0.98,
                    clip_range=0.2,
                    clip_range_vf=None,
                    normalize_advantage=True,
                    ent_coef=0.001,
                    vf_coef=0.7,
                    max_grad_norm=0.5,
                    use_sde=False,
                    sde_sample_freq=-1,
                    target_kl=0.02,
                    policy_kwargs=policy_kwargs,
                    tensorboard_log=self.log_dir,
                    device=device_str,
                    verbose=1
                )

        except Exception as e:
            print(f"智能体创建失败，使用默认设置: {e}")
            safe_n_steps = 1024
            safe_batch_size = min(128, safe_n_steps * self.num_envs)

            if self.algorithm == 'trpo' and TRPO_AVAILABLE:
                # TRPO默认参数
                model = TRPO(
                    policy='MlpPolicy',
                    env=train_env,
                    learning_rate=learning_rate,
                    n_steps=safe_n_steps,
                    batch_size=safe_batch_size,
                    gamma=0.99,
                    tensorboard_log=self.log_dir,
                    device=device_str,
                    verbose=1
                )
            else:
                # PPO默认参数
                model = PPO(
                    policy='MlpPolicy',
                    env=train_env,
                    learning_rate=learning_rate,
                    n_steps=safe_n_steps,
                    batch_size=safe_batch_size,
                    n_epochs=10,
                    gamma=0.99,
                    gae_lambda=0.95,
                    clip_range=0.2,
                    ent_coef=0.005,
                    vf_coef=0.5,
                    tensorboard_log=self.log_dir,
                    device=device_str,
                    verbose=1
                )

        print(f"{self.algorithm.upper()}智能体创建完成!")

        total_params = sum(p.numel() for p in model.policy.parameters())
        trainable_params = sum(p.numel() for p in model.policy.parameters() if p.requires_grad)
        print(f"总参数数量: {total_params:,}")
        print(f"可训练参数数量: {trainable_params:,}")

        return model

    def create_callbacks(self):
        print("\n设置回调函数...")

        # 创建评估环境（不添加监控器）
        eval_env = self._create_base_environment()

        eval_callback = FixedEvalCallback(
            eval_env,
            best_model_save_path=f"{self.model_dir}/best_model",
            log_path=self.log_dir,
            eval_freq=20000,
            n_eval_episodes=5,
            deterministic=False,
            render=False,
            verbose=1
        )

        checkpoint_callback = CheckpointCallback(
            save_freq=50000,
            save_path=f"{self.model_dir}/checkpoints",
            name_prefix=f"lunar_lander_{self.algorithm}"
        )

        progress_callback = ProgressCallback(check_freq=2500)
        progress_callback.is_continued_training = self.is_continued_training

        optimization_callback = PerformanceOptimizationCallback(check_freq=5000)

        callbacks = CallbackList([eval_callback, checkpoint_callback, progress_callback, optimization_callback])

        return callbacks

    def train(self):
        print("\n" + "=" * 70)
        if self.is_continued_training:
            print(f"开始{self.algorithm.upper()}算法继续训练...")
        else:
            print(f"开始{self.algorithm.upper()}算法训练...")
        print(f"总训练步数: {self.total_timesteps:,}")
        print("=" * 70)

        # 创建智能体
        self.model = self.create_agent(
            learning_rate=0.00025,
            n_steps=1024,
            batch_size=256
        )

        if self.is_continued_training and self.continue_timesteps > 0:
            self.model.num_timesteps = self.continue_timesteps

        # 创建回调
        callbacks = self.create_callbacks()

        # 保存训练配置
        self._save_training_config()

        try:
            # 单阶段训练
            self.model.learn(
                total_timesteps=self.total_timesteps,
                callback=callbacks,
                reset_num_timesteps=not self.is_continued_training,
                tb_log_name=f"{self.algorithm.upper()}_LunarLander"
            )

            # 保存最终模型
            final_model_path = f"{self.model_dir}/final_model"
            self.model.save(final_model_path)
            print(f"\n最终模型已保存至: {final_model_path}")

            # 评估
            print("\n模型评估:")
            self.evaluate_trained_model(num_episodes=10)

            if self.use_gpu:
                torch.cuda.empty_cache()

            return True

        except KeyboardInterrupt:
            print(f"\n{self.algorithm.upper()}训练被用户中断")
            interrupted_model_path = f"{self.model_dir}/interrupted_model"
            self.model.save(interrupted_model_path)
            print(f"中断模型已保存至: {interrupted_model_path}")

            if self.use_gpu:
                torch.cuda.empty_cache()
            return False

        except Exception as e:
            print(f"\n{self.algorithm.upper()}训练过程中发生错误: {str(e)}")
            import traceback
            traceback.print_exc()
            return False

    def _save_training_config(self):
        config_path = os.path.join(self.log_dir, "training_config.json")

        config = {
            'timestamp': self.timestamp,
            'seed': self.seed,
            'algorithm': self.algorithm,
            'use_gpu': self.use_gpu,
            'use_multiprocessing': self.use_multiprocessing,
            'num_envs': self.num_envs,
            'total_timesteps': self.total_timesteps,
            'device': str(self.device),
            'platform': sys.platform,
            'is_continued_training': self.is_continued_training,
            'continue_from_model': self.continue_from_model,
            'continue_timesteps': self.continue_timesteps,
            'optimization_notes': '使用TRPO算法，修复监控器文件关闭问题'
        }

        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

        print(f"训练配置已保存至: {config_path}")

    def _evaluate_current_performance(self, n_episodes=5):
        print(f"\n当前性能评估 ({n_episodes}次测试):")

        test_env = gym.make(
            'LunarLander-v2',
            render_mode='rgb_array',
            continuous=False
        )

        test_env = FuelEfficientRewardShapingWrapper(test_env, fuel_efficiency_weight=1.0)

        total_rewards = []
        successful_landings = 0
        fuel_consumptions = []

        for episode in range(n_episodes):
            obs, _ = test_env.reset()
            done = False
            episode_reward = 0
            steps = 0

            while not done:
                action, _ = self.model.predict(obs, deterministic=False)

                if isinstance(action, np.ndarray):
                    action = int(action.item() if hasattr(action, 'item') else action[0])

                obs, reward, terminated, truncated, info = test_env.step(action)
                done = terminated or truncated

                episode_reward += reward
                steps += 1

                if steps > 1000:
                    done = True

            total_rewards.append(episode_reward)

            if episode_reward > 200:
                successful_landings += 1

            if 'fuel_consumed' in info:
                fuel_consumptions.append(info['fuel_consumed'])

        mean_reward = np.mean(total_rewards)
        std_reward = np.std(total_rewards)
        success_rate = successful_landings / n_episodes * 100

        print(f"  平均奖励: {mean_reward:.1f} (±{std_reward:.1f})")
        print(f"  成功率: {success_rate:.1f}% ({successful_landings}/{n_episodes})")

        if fuel_consumptions:
            mean_fuel = np.mean(fuel_consumptions)
            print(f"  平均燃料消耗: {mean_fuel:.1f}")

        test_env.close()
        return mean_reward, success_rate

    def evaluate_trained_model(self, num_episodes=20):
        if not hasattr(self, 'model'):
            print("请先训练模型或加载已有模型")
            return None

        print("\n" + "=" * 60)
        print("最终模型评估")
        print("=" * 60)

        test_env = gym.make(
            'LunarLander-v2',
            render_mode='rgb_array',
            continuous=False
        )

        test_env = FuelEfficientRewardShapingWrapper(test_env, fuel_efficiency_weight=1.0)

        total_rewards = []
        successful_landings = 0
        action_counts = [0, 0, 0, 0]
        fuel_consumptions = []
        landing_errors = []

        for episode in range(num_episodes):
            obs, _ = test_env.reset()
            done = False
            episode_reward = 0
            steps = 0
            final_x = 0

            while not done:
                action, _ = self.model.predict(obs, deterministic=True)

                if isinstance(action, np.ndarray):
                    action = int(action.item() if hasattr(action, 'item') else action[0])

                if 0 <= action < 4:
                    action_counts[action] += 1

                obs, reward, terminated, truncated, info = test_env.step(action)
                done = terminated or truncated

                episode_reward += reward
                steps += 1

                if steps > 1000:
                    done = True

                final_x = obs[0]

            total_rewards.append(episode_reward)

            if episode_reward > 200:
                successful_landings += 1
                landing_errors.append(abs(final_x))

            if 'fuel_consumed' in info:
                fuel_consumptions.append(info['fuel_consumed'])

            if (episode + 1) % 5 == 0:
                print(f"  已完成 {episode + 1}/{num_episodes} 次测试")

        mean_reward = np.mean(total_rewards)
        std_reward = np.std(total_rewards)
        success_rate = successful_landings / num_episodes * 100

        test_env.close()

        print(f"\n评估结果 ({num_episodes}次测试):")
        print(f"平均奖励: {mean_reward:.2f} ± {std_reward:.2f}")
        print(f"成功率: {success_rate:.1f}% ({successful_landings}/{num_episodes})")

        total_actions = sum(action_counts)
        if total_actions > 0:
            print(f"\n动作分布:")
            action_names = ["无动作", "左引擎", "主引擎", "右引擎"]
            for i, count in enumerate(action_counts):
                percentage = count / total_actions * 100
                print(f"  {action_names[i]}: {count}次 ({percentage:.1f}%)")

        if fuel_consumptions:
            mean_fuel = np.mean(fuel_consumptions)
            std_fuel = np.std(fuel_consumptions)
            print(f"\n燃料消耗: {mean_fuel:.1f} (±{std_fuel:.1f})")

        if landing_errors:
            mean_error = np.mean(landing_errors)
            print(f"着陆误差: {mean_error:.3f}")

        return mean_reward, std_reward

    def save_training_summary(self):
        summary_path = os.path.join(self.log_dir, "training_summary.txt")

        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            if self.is_continued_training:
                f.write(f"LUNAR LANDER {self.algorithm.upper()}算法训练摘要\n")
            else:
                f.write(f"LUNAR LANDER {self.algorithm.upper()}算法训练摘要\n")
            f.write("=" * 70 + "\n\n")

            f.write(f"训练时间: {self.timestamp}\n")
            f.write(f"随机种子: {self.seed}\n")
            f.write(f"使用算法: {self.algorithm.upper()}\n")
            f.write(f"日志目录: {self.log_dir}\n")
            f.write(f"模型目录: {self.model_dir}\n")
            f.write(f"总训练步数: {self.total_timesteps:,}\n")

            if hasattr(self, 'model'):
                f.write(f"\n模型信息:\n")
                f.write(f"  算法: {self.algorithm.upper()}\n")
                f.write(f"  训练步数: {self.model.num_timesteps:,}\n")

        print(f"\n训练摘要已保存至: {summary_path}")

    def close(self):
        if hasattr(self, 'env'):
            self.env.close()

        if self.use_gpu:
            torch.cuda.empty_cache()

        print("\n环境已关闭")


def install_sb3_contrib():
    """安装sb3-contrib包"""
    print("正在安装sb3-contrib...")
    try:
        # 使用subprocess来安装包
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "sb3-contrib"],
            capture_output=True,
            text=True,
            check=True
        )
        print("安装输出:", result.stdout)
        if result.stderr:
            print("安装错误:", result.stderr)
        return True
    except subprocess.CalledProcessError as e:
        print(f"安装失败: {e}")
        print(f"错误输出: {e.stderr}")
        return False


def check_and_install_trpo():
    """检查并安装TRPO"""
    # 重新导入以更新TRPO_AVAILABLE状态
    try:
        from sb3_contrib import TRPO
        print("TRPO已可用")
        return True, True
    except ImportError:
        print("TRPO不可用，需要安装sb3-contrib")
        install_choice = input("是否现在安装sb3-contrib? (y/n, 默认y): ").strip().lower()
        if install_choice == '' or install_choice not in ['n', 'no']:
            if install_sb3_contrib():
                try:
                    from sb3_contrib import TRPO
                    print("sb3-contrib安装成功! TRPO算法现在可用。")
                    return True, True
                except ImportError:
                    print("安装成功但导入失败")
                    return False, False
            else:
                print("安装失败")
                return False, False
        else:
            return False, False


def main():
    print("LUNAR LANDER 强化学习训练（支持TRPO和PPO算法）")
    print("=" * 70)

    print("\n训练选项:")
    print("1. 创建新的模型并训练")
    print("2. 从已有模型继续训练")

    choice = input("\n请输入选择 (1-2, 默认1): ").strip()
    if choice == '':
        choice = '1'

    continue_from_model = None
    continue_timesteps = 0

    if choice == '2':
        latest_model = find_latest_model()
        if latest_model:
            print(f"\n找到最新模型: {latest_model}")
            use_latest = input("是否使用这个模型继续训练? (y/n, 默认y): ").strip().lower()
            if use_latest == '' or use_latest not in ['n', 'no']:
                continue_from_model = latest_model
            else:
                model_path = input("\n请输入模型文件完整路径: ").strip()
                if os.path.exists(model_path):
                    continue_from_model = model_path
        else:
            model_path = input("\n请输入模型文件完整路径: ").strip()
            if os.path.exists(model_path):
                continue_from_model = model_path

        if continue_from_model:
            timesteps_input = input("模型已训练步数 (默认0): ").strip()
            continue_timesteps = int(timesteps_input) if timesteps_input else 0

    print("\n训练配置:")

    # 算法选择
    print("\n算法选择:")
    print("1. TRPO (Trust Region Policy Optimization)")
    print("2. PPO (Proximal Policy Optimization)")

    algo_choice = input("请选择算法 (1-2, 默认1): ").strip()
    if algo_choice == '':
        algo_choice = '1'

    if algo_choice == '2':
        algorithm = 'ppo'
    else:
        algorithm = 'trpo'

    # 检查TRPO是否可用
    if algorithm == 'trpo':
        trpo_installed, trpo_available = check_and_install_trpo()
        if not trpo_available:
            print("TRPO不可用，将使用PPO算法")
            algorithm = 'ppo'

    seed_input = input("随机种子 (默认42): ").strip()
    seed = int(seed_input) if seed_input else 42

    use_gpu = torch.cuda.is_available()
    if use_gpu:
        print(f"检测到GPU: {torch.cuda.get_device_name(0)}")
        use_gpu_input = input("是否使用GPU训练? (y/n, 默认y): ").strip().lower()
        if use_gpu_input == '' or use_gpu_input not in ['n', 'no']:
            use_gpu = True
        else:
            use_gpu = False
    else:
        use_gpu = False

    trainer = LunarLanderTrainingGPU(
        seed=seed,
        use_gpu=use_gpu,
        use_multiprocessing=False,
        continue_from_model=continue_from_model,
        continue_timesteps=continue_timesteps,
        algorithm=algorithm
    )

    try:
        success = trainer.train()

        if success:
            trainer.save_training_summary()
            print("\n" + "=" * 70)
            print(f"{algorithm.upper()}训练完成！")
            print("=" * 70)
            print(f"\n模型保存位置:")
            print(f"  最佳模型: {trainer.model_dir}/best_model/")
            print(f"  最终模型: {trainer.model_dir}/final_model.zip")

    except Exception as e:
        print(f"\n训练错误: {str(e)}")
        import traceback
        traceback.print_exc()

    finally:
        trainer.close()


if __name__ == "__main__":
    main()