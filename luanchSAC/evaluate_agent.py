
"""
评估训练好的Lunar Lander智能体
"""

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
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
        "SimHei",           # Windows
        "SimSun",           # Windows
        "Arial Unicode MS", # Mac
        "DejaVu Sans",      # Linux
        "sans-serif"        # 回退字体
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


class LunarLanderEvaluator:
    def __init__(self, model_path=None):
        """
        初始化评估器
        """
        if model_path is None:
            model_path = self._find_latest_model()

        print("=" * 60)
        print("Lunar Lander 智能体评估")
        print("=" * 60)

        # 创建评估环境
        self.env = gym.make(
            'LunarLander-v2',
            render_mode='rgb_array',
            continuous=False
        )

        # 加载模型
        print(f"\n加载模型: {model_path}")
        self.model = PPO.load(model_path)
        print("模型加载完成!")

        # 评估结果存储
        self.results = {}

        # 动作名称映射
        self.action_names = {
            0: 'No Engine',
            1: 'Left Engine',
            2: 'Main Engine',
            3: 'Right Engine'
        }

    def _find_latest_model(self):
        """查找最新的模型文件"""
        # 多种可能的模型路径
        model_patterns = [
            "models/lunar_lander_*/best_model/best_model.zip",
            "models/lunar_lander_*/final_model.zip",
            "models/lunar_lander_*/*.zip",
            "logs/lunar_lander_*/best_model.zip",
            "logs/lunar_lander_*/final_model.zip",
            "logs/lunar_lander_*/*.zip"
        ]

        model_path = None

        for pattern in model_patterns:
            model_files = glob.glob(pattern)
            if model_files:
                # 选择最新的文件
                model_path = max(model_files, key=os.path.getmtime)
                print(f"找到模型: {model_path}")
                break

        if model_path is None:
            raise FileNotFoundError("未找到任何模型文件，请先运行训练脚本")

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
            print(f"   Average Landing Error: {successful_landings['final_position'].apply(lambda x: abs(x[0])).mean():.3f}")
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

        # 性能指标
        print(f"\n5. Performance Metrics:")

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

        # 给出改进建议
        self._provide_improvement_suggestions(df, total_score)

    def _provide_improvement_suggestions(self, df, total_score):
        """提供改进建议"""
        print(f"\n6. Improvement Suggestions:")

        avg_reward = df['reward'].mean()
        success_rate = df['landing_success'].mean() * 100
        fuel_consumption = df['fuel_consumed'].mean()

        if total_score < 30:
            print("   ⚠️  Performance is poor. Consider:")
            print("      - Increasing training timesteps (1M+)")
            print("      - Using a simpler reward function initially")
            print("      - Starting from a pre-trained model")

        if success_rate < 20:
            print("   ⚠️  Low success rate. Suggestions:")
            print("      - Add reward shaping for intermediate goals")
            print("      - Use curriculum learning (start from easy)")
            print("      - Increase discount factor (gamma)")

        if fuel_consumption > 100:
            print("   ⚠️  High fuel consumption. Suggestions:")
            print("      - Add fuel penalty to reward function")
            print("      - Encourage smoother control")
            print("      - Use smaller learning rate")

        if df['reward'].std() > 100:
            print("   ⚠️  High reward variance. Suggestions:")
            print("      - Use larger batch size")
            print("      - Increase number of parallel environments")
            print("      - Add entropy regularization")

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

        # 9. 综合性能雷达图
        ax9 = plt.subplot(3, 3, 9, projection='polar')

        # 计算各项指标
        categories = ['Success', 'Avg Reward', 'Fuel Eff', 'Stability', 'Consistency']

        success_rate_val = df['landing_success'].mean() * 100
        avg_reward_val = min(df['reward'].mean() / 3, 100)
        fuel_efficiency_val = 0
        if len(successful_df) > 0:
            avg_fuel = successful_df['fuel_consumed'].mean()
            fuel_efficiency_val = max(100 - avg_fuel, 0)

        # 稳定性
        stability_val = max(100 - df['reward'].std() / 2, 0)

        # 一致性
        if len(df) >= 20:
            first_10_avg = df.iloc[:10]['reward'].mean()
            last_10_avg = df.iloc[-10:]['reward'].mean()
            consistency_val = 100 - abs(last_10_avg - first_10_avg) * 2
        else:
            consistency_val = 80

        values = [success_rate_val, avg_reward_val, fuel_efficiency_val,
                  stability_val, consistency_val]

        N = len(categories)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        values += values[:1]
        angles += angles[:1]

        ax9.plot(angles, values, 'o-', linewidth=2)
        ax9.fill(angles, values, alpha=0.25)
        ax9.set_xticks(angles[:-1])
        ax9.set_xticklabels(categories)
        ax9.set_ylim(0, 100)
        ax9.set_title('Performance Radar')

        plt.suptitle('Lunar Lander Agent Comprehensive Evaluation', fontsize=16, y=1.02)
        plt.tight_layout()

        # 保存图表
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        plt.savefig(f'evaluation_report_{timestamp}.png', dpi=300, bbox_inches='tight')
        plt.show()

        print(f"Evaluation report saved as: evaluation_report_{timestamp}.png")

    def _save_results(self, df):
        """
        保存评估结果
        """
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        filename = f'evaluation_results_{timestamp}.csv'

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
        report_filename = f'evaluation_summary_{timestamp}.txt'

        with open(report_filename, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("Lunar Lander Agent Evaluation Report\n")
            f.write("=" * 70 + "\n\n")

            f.write(f"Evaluation Time: {timestamp}\n")
            f.write(f"Total Tests: {len(df)}\n\n")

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
        evaluator = LunarLanderEvaluator()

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

        print("\nPerformance Analysis and Recommendations:")
        print("-" * 50)

        if success_rate > 90 and avg_reward > 200:
            print("Excellent performance! Consider:")
            print("  - Increasing environment difficulty")
            print("  - Trying continuous control mode")
            print("  - Adding random wind disturbances")
        elif success_rate > 70:
            print("Good performance! Suggestions for improvement:")
            print("  - Fine-tune hyperparameters")
            print("  - Add reward shaping for fuel efficiency")
            print("  - Increase training diversity")
        elif success_rate > 50:
            print("Average performance. Recommendations:")
            print("  - Continue training with more timesteps")
            print("  - Adjust learning rate and gamma")
            print("  - Use prioritized experience replay")
        else:
            print("Poor performance. Urgent improvements needed:")
            print("  - Train from scratch with more timesteps (2M+)")
            print("  - Use simpler reward function initially")
            print("  - Implement curriculum learning")
            print("  - Consider using a different algorithm (DDPG, SAC)")

        if results_df['fuel_consumed'].mean() > 50:
            print("\nFuel efficiency improvements:")
            print("  - Add fuel penalty: reward -= 0.01 per main engine use")
            print("  - Encourage hovering behavior with small rewards")
            print("  - Use smoother action selection")

    except FileNotFoundError as e:
        print(f"\nError: {str(e)}")
        print("\nPlease run training script first: python train_agent.py")
    except Exception as e:
        print(f"\nError during evaluation: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()