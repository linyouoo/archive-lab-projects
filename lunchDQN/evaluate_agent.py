"""
评估训练好的Lunar Lander智能体 - DQN版本
"""

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
from scipy import stats
import os
import glob
import warnings


# 设置中文字体
def setup_chinese_font():
    """配置中文字体支持"""
    font_options = [
        "Microsoft YaHei",  # Windows
        "SimHei",  # Windows
        "SimSun",  # Windows
        "Arial Unicode MS",  # Mac
        "DejaVu Sans",  # Linux
        "sans-serif"  # 回退字体
    ]

    for font_name in font_options:
        try:
            matplotlib.rcParams['font.sans-serif'] = [font_name]
            matplotlib.rcParams['axes.unicode_minus'] = False
            plt.rcParams['font.sans-serif'] = [font_name]
            print(f"使用字体: {font_name}")
            return True
        except:
            continue

    print("警告: 未找到合适的中文字体，将使用英文字体")
    return False


# 初始化中文字体
setup_chinese_font()

# 过滤警告
warnings.filterwarnings('ignore', message='pkg_resources is deprecated')


class LunarLanderDQNEvaluator:
    def __init__(self, model_path=None):
        """
        初始化DQN评估器
        """
        if model_path is None:
            model_path = self._find_latest_dqn_model()

        print("=" * 60)
        print("Lunar Lander DQN 智能体评估")
        print("=" * 60)

        # 创建评估环境
        self.env = gym.make(
            'LunarLander-v2',
            render_mode='rgb_array',
            continuous=False
        )

        # 加载模型 - 使用DQN
        print(f"\n加载DQN模型: {model_path}")
        self.model = DQN.load(model_path)
        print("DQN模型加载完成!")
        print(f"探索率: {self.model.exploration_rate:.4f}")
        print(f"训练步数: {self.model.num_timesteps:,}")

        # 评估结果存储
        self.results = {}

        # 动作名称映射
        self.action_names = {
            0: 'No Engine',
            1: 'Left Engine',
            2: 'Main Engine',
            3: 'Right Engine'
        }

    def _find_latest_dqn_model(self):
        """查找最新的DQN模型文件"""
        # 多种可能的模型路径（优先查找包含dqn的路径）
        model_patterns = [
            "models/lunar_lander_dqn_*/best_model/best_model.zip",
            "models/lunar_lander_dqn_*/final_model.zip",
            "models/lunar_lander_*/best_model/best_model.zip",
            "models/lunar_lander_*/final_model.zip",
            "models/lunar_lander_dqn_*/*.zip",
            "models/lunar_lander_*/*.zip",
            "logs/lunar_lander_dqn_*/best_model.zip",
            "logs/lunar_lander_dqn_*/final_model.zip",
            "logs/lunar_lander_*/best_model.zip",
            "logs/lunar_lander_*/final_model.zip"
        ]

        model_path = None
        found_dqn = False

        for pattern in model_patterns:
            model_files = glob.glob(pattern)
            if model_files:
                # 优先选择包含dqn的模型
                dqn_files = [f for f in model_files if 'dqn' in f.lower()]
                if dqn_files:
                    model_files = dqn_files
                    found_dqn = True

                # 选择最新的文件
                model_path = max(model_files, key=os.path.getmtime)
                print(f"找到{'DQN' if found_dqn else '模型'}文件: {model_path}")
                break

        if model_path is None:
            raise FileNotFoundError("未找到任何模型文件，请先运行训练脚本")
        elif not found_dqn:
            print("警告: 找到的模型可能不是DQN模型，尝试加载...")

        return model_path

    def comprehensive_evaluation(self, num_episodes=100):
        """
        全面评估智能体性能
        """
        print(f"\n开始全面评估 ({num_episodes}次测试)...")

        # 收集数据
        all_episodes_data = []

        for episode in range(num_episodes):
            if (episode + 1) % 20 == 0:
                print(f"  正在测试第 {episode + 1}/{num_episodes} 次...")

            episode_data = self._run_single_evaluation(episode)
            all_episodes_data.append(episode_data)

        # 转换为DataFrame
        df = pd.DataFrame(all_episodes_data)

        # 分析结果
        self._analyze_results(df)

        # 可视化结果（使用英文标签避免字体问题）
        self._visualize_results(df)

        # 保存结果
        self._save_results(df)

        return df

    def _run_single_evaluation(self, episode_num):
        """
        运行单次评估
        """
        obs, _ = self.env.reset()
        done = False
        episode_data = {
            'episode': episode_num,
            'reward': 0,
            'steps': 0,
            'fuel_consumed': 0,
            'actions': [],
            'final_position': None,
            'final_velocity': None,
            'final_angle': None,
            'landing_success': False,
            'crash': False,
            'out_of_bounds': False,
            'timeout': False,
            'positions': [],
            'velocities': [],
            'angles': []
        }

        max_steps = 1000  # 最大步数限制

        while not done and episode_data['steps'] < max_steps:
            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = self.env.step(action)

            # 记录数据 - 确保action是标量值
            episode_data['reward'] += reward
            episode_data['steps'] += 1

            # 转换action为标量整数
            if isinstance(action, (np.ndarray, list)):
                action = int(action.item() if hasattr(action, 'item') else action[0])
            episode_data['actions'].append(action)

            episode_data['positions'].append((obs[0], obs[1]))
            episode_data['velocities'].append((obs[2], obs[3]))
            episode_data['angles'].append(obs[4])

            # 统计燃料消耗（主引擎）
            if action == 2:
                episode_data['fuel_consumed'] += 1

            done = terminated or truncated

        # 检查是否超时
        if episode_data['steps'] >= max_steps:
            episode_data['timeout'] = True
            done = True

        # 记录最终状态
        episode_data['final_position'] = (obs[0], obs[1])
        episode_data['final_velocity'] = (obs[2], obs[3])
        episode_data['final_angle'] = obs[4]

        # 判断着陆结果
        self._analyze_landing_result(episode_data, obs, done)

        return episode_data

    def _analyze_landing_result(self, episode_data, final_obs, done):
        """
        分析着陆结果
        """
        x, y = final_obs[0], final_obs[1]

        # 判断结果类型
        if episode_data['timeout']:
            episode_data['result'] = 'timeout'
        elif not done:  # 未完成
            episode_data['result'] = 'incomplete'
        elif abs(y) > 1.5:  # 飞出边界
            episode_data['result'] = 'out_of_bounds'
            episode_data['out_of_bounds'] = True
        elif episode_data['reward'] < -100:  # 奖励很低，可能是坠毁
            episode_data['result'] = 'crash'
            episode_data['crash'] = True
        else:
            # 检查是否成功着陆
            if len(final_obs) >= 8:
                left_leg = final_obs[6]
                right_leg = final_obs[7]
                if left_leg > 0 and right_leg > 0 and abs(y) < 0.1:
                    episode_data['result'] = 'success'
                    episode_data['landing_success'] = True
                else:
                    episode_data['result'] = 'hard_landing'
            else:
                episode_data['result'] = 'unknown'

    def _analyze_results(self, df):
        """
        分析评估结果
        """
        print("\n" + "=" * 60)
        print("评估结果分析")
        print("=" * 60)

        total_episodes = len(df)

        # 成功率统计
        success_rate = df['landing_success'].mean() * 100
        crash_rate = df['crash'].mean() * 100
        out_of_bounds_rate = df['out_of_bounds'].mean() * 100

        print(f"\n1. Landing Result Statistics:")
        print(f"   Total Tests: {total_episodes}")
        print(f"   Success Rate: {success_rate:.1f}% ({df['landing_success'].sum()} times)")
        print(f"   Crash Rate: {crash_rate:.1f}% ({df['crash'].sum()} times)")
        print(f"   Out of Bounds: {out_of_bounds_rate:.1f}% ({df['out_of_bounds'].sum()} times)")

        # 奖励统计
        print(f"\n2. Reward Statistics:")
        print(f"   Average Reward: {df['reward'].mean():.2f} (±{df['reward'].std():.2f})")
        print(f"   Median Reward: {df['reward'].median():.2f}")
        print(f"   Max Reward: {df['reward'].max():.2f}")
        print(f"   Min Reward: {df['reward'].min():.2f}")

        # 成功着陆的额外统计
        successful_landings = df[df['landing_success']]
        if len(successful_landings) > 0:
            print(f"\n3. Successful Landing Details:")
            print(
                f"   Average Landing Error: {successful_landings['final_position'].apply(lambda x: abs(x[0])).mean():.3f}")
            print(f"   Average Fuel Consumption: {successful_landings['fuel_consumed'].mean():.1f}")
            print(f"   Average Steps: {successful_landings['steps'].mean():.1f}")

            # 计算着陆速度
            landing_speeds = successful_landings['final_velocity'].apply(
                lambda v: np.sqrt(v[0] ** 2 + v[1] ** 2)
            )
            print(f"   Average Landing Speed: {landing_speeds.mean():.3f}")

        # 动作分布分析
        print(f"\n4. Action Distribution Analysis:")
        all_actions = []
        for actions in df['actions']:
            all_actions.extend(actions)

        # 确保所有动作都是整数类型
        all_actions = [int(action) for action in all_actions]
        action_counts = pd.Series(all_actions).value_counts().sort_index()

        for action, count in action_counts.items():
            percentage = count / len(all_actions) * 100
            action_name = self.action_names.get(action, f'Action {action}')
            print(f"   {action_name}: {count} times ({percentage:.1f}%)")

        # DQN特有指标
        print(f"\n5. DQN-Specific Metrics:")
        if hasattr(self.model, 'exploration_rate'):
            print(f"   Final Exploration Rate: {self.model.exploration_rate:.4f}")

        # 计算Q值统计
        if hasattr(self.model, 'policy'):
            try:
                # 尝试获取Q值分布信息
                print(f"   Policy Network: {self.model.policy.__class__.__name__}")
            except:
                pass

        # 性能指标
        print(f"\n6. Performance Metrics:")

        # 成功率权重
        success_score = success_rate / 100 * 40  # 40 points

        # 奖励分数（归一化到0-30分）
        max_possible_reward = 300  # 估计的最大可能奖励
        reward_score = min(df['reward'].mean() / max_possible_reward * 30, 30)

        # 燃料效率分数（0-20分）
        if len(successful_landings) > 0:
            avg_fuel = successful_landings['fuel_consumed'].mean()
            fuel_score = max(20 - (avg_fuel / 50), 0)  # 调整系数
        else:
            fuel_score = 0

        # 稳定性分数（0-10分）
        stability_score = min(10 - df['reward'].std() / 100, 10)

        total_score = success_score + reward_score + fuel_score + stability_score

        print(f"   Success Score: {success_score:.1f}/40")
        print(f"   Reward Score: {reward_score:.1f}/30")
        print(f"   Fuel Efficiency Score: {fuel_score:.1f}/20")
        print(f"   Stability Score: {stability_score:.1f}/10")
        print(f"   Total Score: {total_score:.1f}/100")

        # DQN特定建议
        self._provide_dqn_improvement_suggestions(df, total_score)

    def _provide_dqn_improvement_suggestions(self, df, total_score):
        """提供DQN特定的改进建议"""
        print(f"\n7. DQN-Specific Improvement Suggestions:")

        avg_reward = df['reward'].mean()
        success_rate = df['landing_success'].mean() * 100
        fuel_consumption = df['fuel_consumed'].mean()

        if total_score < 30:
            print("   ⚠️  Performance is poor. DQN-specific considerations:")
            print("      - Increase buffer size for better experience replay")
            print("      - Use higher final exploration rate (e.g., 0.1)")
            print("      - Implement Double DQN or Dueling DQN")
            print("      - Try prioritized experience replay")

        if success_rate < 20:
            print("   ⚠️  Low success rate. Suggestions:")
            print("      - Increase exploration fraction to 0.4-0.5")
            print("      - Use larger replay buffer (100k+)")
            print("      - Implement epsilon-greedy with linear decay")
            print("      - Train for more timesteps (DQN converges slower)")

        if self.model.exploration_rate < 0.05 and success_rate < 50:
            print("   ⚠️  Exploration rate too low. Suggestions:")
            print("      - Increase exploration_final_eps to 0.05-0.1")
            print("      - Use epsilon annealing over more steps")

        if fuel_consumption > 100:
            print("   ⚠️  High fuel consumption. Suggestions:")
            print("      - Add larger fuel penalty to reward function")
            print("      - Use target network with slower update (tau=0.01)")
            print("      - Implement reward clipping")

        if df['reward'].std() > 100:
            print("   ⚠️  High reward variance. Suggestions:")
            print("      - Increase batch size to 128 or 256")
            print("      - Use gradient clipping (max_grad_norm=1.0)")
            print("      - Implement learning rate annealing")

    def _visualize_results(self, df):
        """
        可视化评估结果（使用英文标签）
        """
        print("\nGenerating visualization charts...")

        # 设置样式
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")

        fig = plt.figure(figsize=(16, 12))

        # 1. 奖励分布直方图
        ax1 = plt.subplot(3, 3, 1)
        ax1.hist(df['reward'], bins=30, alpha=0.7, edgecolor='black')
        ax1.axvline(df['reward'].mean(), color='red', linestyle='--', label=f'Mean={df["reward"].mean():.1f}')
        ax1.set_xlabel('Episode Reward')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Reward Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 着陆结果饼图
        ax2 = plt.subplot(3, 3, 2)
        result_counts = [
            df['landing_success'].sum(),
            df['crash'].sum(),
            df['out_of_bounds'].sum()
        ]
        result_labels = ['Success', 'Crash', 'Out of Bounds']
        colors = ['#2ecc71', '#e74c3c', '#f39c12']
        ax2.pie(result_counts, labels=result_labels, colors=colors, autopct='%1.1f%%')
        ax2.set_title('Landing Result Distribution')

        # 3. 燃料消耗箱线图
        ax3 = plt.subplot(3, 3, 3)
        successful_df = df[df['landing_success']]
        if len(successful_df) > 0:
            ax3.boxplot(successful_df['fuel_consumed'])
            ax3.scatter(np.ones(len(successful_df)), successful_df['fuel_consumed'],
                        alpha=0.5, color='blue')
            ax3.set_ylabel('Fuel Consumption')
            ax3.set_title('Fuel Consumption in Successful Landings')
            ax3.set_xticks([])
            ax3.grid(True, alpha=0.3)

        # 4. 步数分布
        ax4 = plt.subplot(3, 3, 4)
        ax4.hist(df['steps'], bins=20, alpha=0.7, edgecolor='black')
        ax4.set_xlabel('Steps')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Episode Length Distribution')
        ax4.grid(True, alpha=0.3)

        # 5. 奖励与燃料消耗散点图
        ax5 = plt.subplot(3, 3, 5)
        scatter = ax5.scatter(df['fuel_consumed'], df['reward'],
                              c=df['steps'], cmap='viridis', alpha=0.6)
        ax5.set_xlabel('Fuel Consumption')
        ax5.set_ylabel('Episode Reward')
        ax5.set_title('Fuel vs Reward')
        plt.colorbar(scatter, ax=ax5, label='Steps')
        ax5.grid(True, alpha=0.3)

        # 6. 动作分布条形图
        ax6 = plt.subplot(3, 3, 6)
        all_actions = []
        for actions in df['actions']:
            all_actions.extend(actions)

        # 确保所有动作都是整数
        all_actions = [int(action) for action in all_actions]
        action_counts = pd.Series(all_actions).value_counts().sort_index()
        action_labels = [self.action_names.get(i, f'A{i}') for i in action_counts.index]

        ax6.bar(range(len(action_counts)), action_counts.values, alpha=0.7)
        ax6.set_xlabel('Action Type')
        ax6.set_ylabel('Usage Count')
        ax6.set_title('Action Usage Distribution')
        ax6.set_xticks(range(len(action_counts)))
        ax6.set_xticklabels(action_labels, rotation=45)
        ax6.grid(True, alpha=0.3)

        # 7. 成功着陆的着陆误差
        ax7 = plt.subplot(3, 3, 7)
        if len(successful_df) > 0:
            landing_errors = successful_df['final_position'].apply(lambda x: abs(x[0]))
            ax7.hist(landing_errors, bins=15, alpha=0.7, edgecolor='black')
            ax7.set_xlabel('Landing Error (horizontal)')
            ax7.set_ylabel('Frequency')
            ax7.set_title('Landing Precision Distribution')
            ax7.grid(True, alpha=0.3)

        # 8. 奖励随时间变化
        ax8 = plt.subplot(3, 3, 8)
        ax8.plot(df['episode'], df['reward'], 'o-', alpha=0.6, linewidth=1)
        ax8.axhline(df['reward'].mean(), color='red', linestyle='--',
                    label=f'Mean={df["reward"].mean():.1f}')
        ax8.set_xlabel('Test Sequence')
        ax8.set_ylabel('Reward')
        ax8.set_title('Reward Consistency')
        ax8.legend()
        ax8.grid(True, alpha=0.3)

        # 9. DQN性能分析图
        ax9 = plt.subplot(3, 3, 9)

        # 计算并显示DQN特有信息
        info_text = f"DQN Agent Analysis\n"
        info_text += f"Exploration Rate: {self.model.exploration_rate:.4f}\n"
        info_text += f"Training Steps: {self.model.num_timesteps:,}\n"

        if hasattr(self.model, 'learning_rate'):
            info_text += f"Learning Rate: {self.model.learning_rate:.6f}\n"

        # 添加性能指标
        success_rate = df['landing_success'].mean() * 100
        avg_reward = df['reward'].mean()
        avg_steps = df['steps'].mean()

        info_text += f"\nPerformance Summary:\n"
        info_text += f"Success Rate: {success_rate:.1f}%\n"
        info_text += f"Avg Reward: {avg_reward:.1f}\n"
        info_text += f"Avg Steps: {avg_steps:.1f}"

        ax9.text(0.1, 0.5, info_text, fontsize=10,
                 verticalalignment='center', transform=ax9.transAxes,
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        ax9.set_axis_off()
        ax9.set_title('DQN Agent Information')

        plt.suptitle('Lunar Lander DQN Agent Comprehensive Evaluation', fontsize=16, y=1.02)
        plt.tight_layout()

        # 保存图表
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        plt.savefig(f'evaluation_report_dqn_{timestamp}.png', dpi=300, bbox_inches='tight')
        plt.show()

        print(f"DQN evaluation report saved as: evaluation_report_dqn_{timestamp}.png")

    def _save_results(self, df):
        """
        保存评估结果
        """
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        filename = f'evaluation_results_dqn_{timestamp}.csv'

        # 准备保存的数据
        save_df = df.copy()

        # 展开嵌套数据
        save_df['final_x'] = save_df['final_position'].apply(lambda x: x[0])
        save_df['final_y'] = save_df['final_position'].apply(lambda x: x[1])
        save_df['final_vx'] = save_df['final_velocity'].apply(lambda v: v[0])
        save_df['final_vy'] = save_df['final_velocity'].apply(lambda v: v[1])

        # 计算额外指标
        save_df['landing_speed'] = save_df.apply(
            lambda row: np.sqrt(row['final_vx'] ** 2 + row['final_vy'] ** 2), axis=1
        )

        # 移除原始嵌套列
        columns_to_drop = ['final_position', 'final_velocity', 'actions',
                           'positions', 'velocities', 'angles']
        for col in columns_to_drop:
            if col in save_df.columns:
                save_df = save_df.drop(col, axis=1)

        # 保存到CSV
        save_df.to_csv(filename, index=False, encoding='utf-8-sig')

        print(f"\nDetailed evaluation results saved to: {filename}")

        # 生成摘要报告
        self._generate_summary_report(save_df, timestamp)

    def _generate_summary_report(self, df, timestamp):
        """
        生成文本摘要报告
        """
        report_filename = f'evaluation_summary_dqn_{timestamp}.txt'

        with open(report_filename, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("Lunar Lander DQN Agent Evaluation Report\n")
            f.write("=" * 70 + "\n\n")

            f.write(f"Evaluation Time: {timestamp}\n")
            f.write(f"Total Tests: {len(df)}\n")
            f.write(f"Algorithm: DQN\n")
            f.write(f"Exploration Rate: {self.model.exploration_rate:.4f}\n")
            f.write(f"Training Steps: {self.model.num_timesteps:,}\n\n")

            f.write("1. Landing Result Statistics:\n")
            f.write(f"   Success Rate: {df['landing_success'].mean() * 100:.1f}%\n")
            f.write(f"   Crash Rate: {df['crash'].mean() * 100:.1f}%\n")
            f.write(f"   Out of Bounds: {df['out_of_bounds'].mean() * 100:.1f}%\n\n")

            f.write("2. Reward Statistics:\n")
            f.write(f"   Average Reward: {df['reward'].mean():.2f} (±{df['reward'].std():.2f})\n")
            f.write(f"   Reward Range: [{df['reward'].min():.2f}, {df['reward'].max():.2f}]\n")
            f.write(f"   Median Reward: {df['reward'].median():.2f}\n\n")

            f.write("3. Efficiency Statistics:\n")
            f.write(f"   Average Steps: {df['steps'].mean():.1f}\n")
            f.write(f"   Average Fuel Consumption: {df['fuel_consumed'].mean():.1f}\n\n")

            if df['landing_success'].sum() > 0:
                successful = df[df['landing_success']]
                f.write("4. Successful Landing Details:\n")
                f.write(f"   Average Landing Error: {successful['final_x'].abs().mean():.3f}\n")
                f.write(f"   Average Landing Speed: {successful['landing_speed'].mean():.3f}\n")
                f.write(f"   Average Fuel for Success: {successful['fuel_consumed'].mean():.1f}\n")

            f.write("\n5. DQN-Specific Information:\n")
            if hasattr(self.model, 'buffer_size'):
                f.write(f"   Replay Buffer Size: {self.model.buffer_size:,}\n")
            if hasattr(self.model, 'learning_rate'):
                f.write(f"   Learning Rate: {self.model.learning_rate:.6f}\n")
            if hasattr(self.model, 'batch_size'):
                f.write(f"   Batch Size: {self.model.batch_size}\n")

            f.write("\n" + "=" * 70 + "\n")
            f.write("Evaluation Complete\n")
            f.write("=" * 70 + "\n")

        print(f"Evaluation summary saved to: {report_filename}")


def main():
    """
    主函数
    """
    try:
        # 创建评估器
        evaluator = LunarLanderDQNEvaluator()

        # 选择评估模式
        print("\nEvaluation Mode Selection:")
        print("1. Quick Evaluation (20 tests)")
        print("2. Standard Evaluation (100 tests)")
        print("3. Comprehensive Evaluation (500 tests)")

        choice = input("\nEnter choice (1-3, default 2): ").strip()

        if choice == '1':
            num_episodes = 20
        elif choice == '3':
            num_episodes = 500
        else:
            num_episodes = 100

        print(f"\nStarting evaluation with {num_episodes} tests...")

        # 执行评估
        results_df = evaluator.comprehensive_evaluation(num_episodes=num_episodes)

        print("\n" + "=" * 60)
        print("Evaluation Complete!")
        print("=" * 60)

        # 建议
        avg_reward = results_df['reward'].mean()
        success_rate = results_df['landing_success'].mean() * 100

        print("\nDQN Performance Analysis and Recommendations:")
        print("-" * 50)

        if success_rate > 90 and avg_reward > 200:
            print("Excellent DQN performance! Consider:")
            print("  - Implementing Double DQN for better stability")
            print("  - Trying Dueling DQN architecture")
            print("  - Experimenting with Noisy Networks for exploration")
        elif success_rate > 70:
            print("Good DQN performance! Suggestions for improvement:")
            print("  - Use prioritized experience replay")
            print("  - Implement multi-step returns (n-step DQN)")
            print("  - Add reward clipping or scaling")
        elif success_rate > 50:
            print("Average DQN performance. Recommendations:")
            print("  - Increase replay buffer size (100k+)")
            print("  - Use larger batch size (128-256)")
            print("  - Implement target network with tau=0.01")
            print("  - Try learning rate annealing")
        else:
            print("Poor DQN performance. Urgent improvements needed:")
            print("  - Train for more timesteps (1M+)")
            print("  - Increase final exploration rate (0.1-0.2)")
            print("  - Implement reward shaping for intermediate goals")
            print("  - Consider using PPO or SAC if DQN continues to struggle")

        if results_df['fuel_consumed'].mean() > 50:
            print("\nFuel efficiency improvements for DQN:")
            print("  - Add fuel penalty: reward -= 0.02 per main engine use")
            print("  - Use shaped rewards for efficient hovering")
            print("  - Implement action repeat or frame skipping")

        # DQN特有建议
        if hasattr(evaluator.model, 'exploration_rate'):
            epsilon = evaluator.model.exploration_rate
            if epsilon < 0.02 and success_rate < 80:
                print("\n⚠️  DQN Exploration Rate Warning:")
                print("  - Consider increasing exploration_final_eps to 0.05-0.1")
                print("  - Use epsilon annealing over more training steps")

    except FileNotFoundError as e:
        print(f"\nError: {str(e)}")
        print("\nPlease run training script first: python train_agent_dqn.py")
    except Exception as e:
        print(f"\nError during evaluation: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()