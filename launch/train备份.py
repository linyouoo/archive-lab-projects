"""
Lunar Lander强化学习训练脚本
使用PPO算法训练智能体控制月球着陆器
"""

import gymnasium as gym
import numpy as np
import torch
import os
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList
from stable_baselines3.common.vec_env import DummyVecEnv
import matplotlib.pyplot as plt
from datetime import datetime

# 设置随机种子以确保可重复性
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class LunarLanderTraining:
    def __init__(self, seed=42):
        """
        初始化训练环境
        """
        set_seed(seed)

        # 创建输出目录
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = f"logs/lunar_lander_{self.timestamp}"
        self.model_dir = f"models/lunar_lander_{self.timestamp}"

        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)

        # 创建环境
        self.env = self._create_environment()

        print("=" * 60)
        print("Lunar Lander 训练环境初始化完成")
        print(f"日志目录: {self.log_dir}")
        print(f"模型目录: {self.model_dir}")
        print("=" * 60)

    def _create_environment(self):
        """
        创建并包装Gymnasium环境
        """
        try:
            env = gym.make(
                'LunarLander-v2',  # 使用v2版本
                render_mode='rgb_array',
                continuous=False,  # 使用离散动作
                enable_wind=True,  # 启用风力
                wind_power=5.0,    # 风力强度
                turbulence_power=1.5  # 湍流强度
            )
            print("成功创建 LunarLander-v3 环境")
        except gym.error.NameNotFound:
            print("LunarLander-v3 不存在，尝试使用 LunarLander-v2")
            env = gym.make(
                'LunarLander-v2',
                render_mode='rgb_array',
                continuous=False
            )

        # 包装环境以监控
        env = Monitor(env, self.log_dir)

        return env

    def create_agent(self, learning_rate=0.0003):
        """
        创建PPO智能体
        """
        print("\n正在创建PPO智能体...")

        # 使用MlpPolicy作为策略网络
        model = PPO(
            policy='MlpPolicy',
            env=self.env,
            learning_rate=learning_rate,
            n_steps=2048,           # 每次更新前收集的步数
            batch_size=64,          # 小批量大小
            n_epochs=10,            # 每次更新的epoch数
            gamma=0.99,             # 折扣因子
            gae_lambda=0.95,        # GAE参数
            clip_range=0.2,         # PPO裁剪参数
            clip_range_vf=None,     # 值函数裁剪
            normalize_advantage=True,
            ent_coef=0.01,          # 熵系数，鼓励探索
            vf_coef=0.5,            # 值函数损失系数
            max_grad_norm=0.5,      # 梯度裁剪
            use_sde=False,
            sde_sample_freq=-1,
            target_kl=None,
            tensorboard_log=self.log_dir,
            device='auto',          # 自动选择设备
            verbose=1
        )

        print("智能体创建完成!")
        return model

    def create_callbacks(self, eval_freq=10000):
        """
        创建训练回调函数
        """
        print("\n设置回调函数...")

        # 评估回调
        eval_callback = EvalCallback(
            self.env,
            best_model_save_path=f"{self.model_dir}/best_model",
            log_path=self.log_dir,
            eval_freq=max(eval_freq // 1, 1),  # 除以环境数量
            n_eval_episodes=5,
            deterministic=True,
            render=False,
            verbose=1
        )

        # 检查点回调
        checkpoint_callback = CheckpointCallback(
            save_freq=50000,
            save_path=f"{self.model_dir}/checkpoints",
            name_prefix="lunar_lander"
        )

        # 组合回调
        callbacks = CallbackList([eval_callback, checkpoint_callback])

        return callbacks

    def train(self, total_timesteps=200000):
        """
        训练智能体
        """
        print("\n" + "=" * 60)
        print("开始训练智能体...")
        print(f"总训练步数: {total_timesteps}")
        print("=" * 60)

        # 创建智能体
        self.model = self.create_agent()

        # 创建回调
        callbacks = self.create_callbacks()

        try:
            # 开始训练
            self.model.learn(
                total_timesteps=total_timesteps,
                callback=callbacks,
                progress_bar=True,
                tb_log_name="PPO"
            )

            # 保存最终模型
            final_model_path = f"{self.model_dir}/final_model"
            self.model.save(final_model_path)
            print(f"\n最终模型已保存至: {final_model_path}")

            return True

        except KeyboardInterrupt:
            print("\n训练被用户中断")
            # 保存中断时的模型
            interrupted_model_path = f"{self.model_dir}/interrupted_model"
            self.model.save(interrupted_model_path)
            print(f"模型已保存至: {interrupted_model_path}")
            return False

        except Exception as e:
            print(f"\n训练过程中发生错误: {str(e)}")
            import traceback
            traceback.print_exc()
            return False

    def evaluate_trained_model(self, num_episodes=20):
        """
        评估训练好的模型
        """
        if not hasattr(self, 'model'):
            print("请先训练模型或加载已有模型")
            return None

        print("\n" + "=" * 60)
        print("评估模型性能...")
        print("=" * 60)

        try:
            # 使用Stable Baselines3的评估函数
            mean_reward, std_reward = evaluate_policy(
                self.model,
                self.env,
                n_eval_episodes=num_episodes,
                deterministic=True,
                render=False,
                warn=True
            )

            print(f"\n评估结果 ({num_episodes}次测试):")
            print(f"平均奖励: {mean_reward:.2f} ± {std_reward:.2f}")

            # 详细分析性能
            self._detailed_analysis(num_episodes)

            return mean_reward, std_reward

        except Exception as e:
            print(f"评估过程中发生错误: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, None

    def _detailed_analysis(self, num_episodes=10):
        """
        详细分析智能体性能
        """
        print("\n详细性能分析:")
        print("-" * 40)

        metrics = {
            '成功着陆': 0,
            '坠毁': 0,
            '飞出边界': 0,
            '平均着陆误差': [],
            '平均燃料消耗': [],
            '平均存活时间': []
        }

        for episode in range(num_episodes):
            try:
                obs, _ = self.env.reset()
                done = False
                episode_reward = 0
                steps = 0
                fuel_consumed = 0

                while not done:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = self.env.step(action)

                    # 统计燃料消耗（主引擎点火）
                    if action == 2:
                        fuel_consumed += 1

                    episode_reward += reward
                    steps += 1
                    done = terminated or truncated

                # 分析着陆结果
                x_pos = obs[0]  # 水平位置
                y_pos = obs[1]  # 垂直位置
                left_leg = obs[6]  # 左腿触地
                right_leg = obs[7]  # 右腿触地

                landing_error = abs(x_pos)

                if terminated:
                    if left_leg > 0 and right_leg > 0 and abs(y_pos) < 0.1:
                        metrics['成功着陆'] += 1
                        metrics['平均着陆误差'].append(landing_error)
                    else:
                        metrics['坠毁'] += 1
                elif truncated:
                    metrics['飞出边界'] += 1

                metrics['平均燃料消耗'].append(fuel_consumed)
                metrics['平均存活时间'].append(steps)

                print(f"测试 {episode + 1}: 奖励={episode_reward:.1f}, 步数={steps}, 燃料={fuel_consumed}")

            except Exception as e:
                print(f"测试 {episode + 1} 出错: {str(e)}")

        # 打印统计结果
        print("\n" + "=" * 60)
        print("性能统计:")
        print("-" * 40)

        total_episodes = num_episodes
        print(f"成功着陆率: {metrics['成功着陆']}/{total_episodes} ({metrics['成功着陆']/total_episodes*100:.1f}%)")
        print(f"坠毁率: {metrics['坠毁']}/{total_episodes} ({metrics['坠毁']/total_episodes*100:.1f}%)")

        if metrics['平均着陆误差']:
            print(f"平均着陆误差: {np.mean(metrics['平均着陆误差']):.3f} (±{np.std(metrics['平均着陆误差']):.3f})")

        if metrics['平均燃料消耗']:
            print(f"平均燃料消耗: {np.mean(metrics['平均燃料消耗']):.1f} (±{np.std(metrics['平均燃料消耗']):.1f})")

        if metrics['平均存活时间']:
            print(f"平均存活时间: {np.mean(metrics['平均存活时间']):.1f} 步")

    def save_training_summary(self):
        """
        保存训练摘要
        """
        summary_path = f"{self.log_dir}/training_summary.txt"

        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("Lunar Lander 训练摘要\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"训练时间: {self.timestamp}\n")
            f.write(f"日志目录: {self.log_dir}\n")
            f.write(f"模型目录: {self.model_dir}\n")

            if hasattr(self, 'model'):
                f.write("\n模型参数:\n")
                f.write(f"  策略网络: {self.model.policy.__class__.__name__}\n")
                f.write(f"  学习率: {self.model.learning_rate}\n")
                f.write(f"  折扣因子: {self.model.gamma}\n")
                f.write(f"  批量大小: {self.model.batch_size}\n")
                f.write(f"  训练步数: {self.model.num_timesteps}\n")

        print(f"\n训练摘要已保存至: {summary_path}")

    def close(self):
        """
        关闭环境
        """
        self.env.close()
        print("\n环境已关闭")

def main():
    """
    主函数
    """
    # 创建训练实例
    trainer = LunarLanderTraining(seed=42)

    try:
        # 训练智能体（减少步数以加快训练）
        success = trainer.train(total_timesteps=100000)  # 训练10万步

        if success:
            # 评估模型
            trainer.evaluate_trained_model(num_episodes=10)

            # 保存训练摘要
            trainer.save_training_summary()

            print("\n" + "=" * 60)
            print("训练完成！")
            print("=" * 60)
            print("\n下一步建议:")
            print("1. 运行 'python visualize_training.py' 查看训练曲线")
            print("2. 运行 'python real_time_demo.py' 观看实时演示")
            print("3. 运行 'python evaluate_agent.py' 进行更详细的评估")

    except Exception as e:
        print(f"主函数发生错误: {str(e)}")
        import traceback
        traceback.print_exc()

    finally:
        # 关闭环境
        trainer.close()

if __name__ == "__main__":
    main()