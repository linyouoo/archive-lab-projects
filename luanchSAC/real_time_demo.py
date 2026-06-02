"""
实时演示训练好的Lunar Lander智能体
"""

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
import time
import os
import glob


class LunarLanderDemo:
    def __init__(self, model_path=None):
        """
        初始化演示环境
        """
        # 如果没有指定模型路径，找到最新的模型
        if model_path is None:
            model_path = self._find_latest_model()

        print("=" * 60)
        print("Lunar Lander 实时演示")
        print("=" * 60)

        # 创建渲染环境
        self.env = gym.make(
            'LunarLander-v2',
            render_mode='human',  # 使用human模式进行渲染
            continuous=False
        )

        # 加载模型
        print(f"\n正在加载模型: {model_path}")
        self.model = PPO.load(model_path)
        print("模型加载完成!")

        # 演示统计
        self.demo_stats = {
            'total_demos': 0,
            'successful_landings': 0,
            'crashes': 0,
            'out_of_bounds': 0,
            'total_reward': 0,
            'total_steps': 0
        }

    def _find_latest_model(self):
        """
        查找最新的模型文件
        """
        # 查找模型目录
        model_dirs = glob.glob("models/lunar_lander_*")
        if not model_dirs:
            raise FileNotFoundError("未找到模型目录，请先运行训练脚本")

        # 选择最新的目录
        latest_dir = max(model_dirs, key=os.path.getmtime)

        # 查找最佳模型
        best_model_path = os.path.join(latest_dir, "best_model", "best_model.zip")
        if os.path.exists(best_model_path):
            return best_model_path

        # 查找最终模型
        final_model_path = os.path.join(latest_dir, "final_model.zip")
        if os.path.exists(final_model_path):
            return final_model_path

        # 查找检查点模型
        checkpoint_files = glob.glob(os.path.join(latest_dir, "checkpoints", "*.zip"))
        if checkpoint_files:
            return max(checkpoint_files, key=os.path.getmtime)

        raise FileNotFoundError(f"在 {latest_dir} 中未找到模型文件")

    def run_demo(self, num_episodes=5, delay_between=2.0):
        """
        运行演示
        """
        print(f"\n准备运行 {num_episodes} 次演示...")
        print("按 Ctrl+C 可以提前结束演示\n")

        try:
            for episode in range(num_episodes):
                print(f"\n{'=' * 40}")
                print(f"演示 #{episode + 1}")
                print(f"{'=' * 40}")

                # 运行单个演示
                episode_result = self._run_single_demo(episode + 1)

                # 更新统计
                self.demo_stats['total_demos'] += 1
                self.demo_stats['total_reward'] += episode_result['reward']
                self.demo_stats['total_steps'] += episode_result['steps']

                result_type = episode_result['result']
                if result_type == 'success':
                    self.demo_stats['successful_landings'] += 1
                elif result_type == 'crash':
                    self.demo_stats['crashes'] += 1
                elif result_type == 'out_of_bounds':
                    self.demo_stats['out_of_bounds'] += 1

                # 演示间的延迟
                if episode < num_episodes - 1:
                    print(f"\n等待 {delay_between} 秒后开始下一次演示...")
                    time.sleep(delay_between)

            # 显示最终统计
            self._display_final_stats()

        except KeyboardInterrupt:
            print("\n\n演示被用户中断")
            self._display_final_stats()

        finally:
            self.env.close()

    def _run_single_demo(self, episode_num):
        """
        运行单次演示
        """
        obs, _ = self.env.reset()
        done = False
        total_reward = 0
        steps = 0

        # 存储轨迹数据用于分析
        trajectory = {
            'positions': [],
            'velocities': [],
            'angles': [],
            'actions': []
        }

        while not done:
            # 渲染环境
            self.env.render()

            # 智能体选择动作
            action, _ = self.model.predict(obs, deterministic=True)

            # 执行动作
            obs, reward, terminated, truncated, info = self.env.step(action)

            # 收集数据
            trajectory['positions'].append((obs[0], obs[1]))
            trajectory['velocities'].append((obs[2], obs[3]))
            trajectory['angles'].append(obs[4])
            trajectory['actions'].append(action)

            total_reward += reward
            steps += 1

            # 慢速演示以便观察
            time.sleep(0.02)

            done = terminated or truncated

        # 分析着陆结果
        result_info = self._analyze_landing_result(obs, total_reward)

        # 显示本次演示结果
        print(f"\n演示 #{episode_num} 完成:")
        print(f"  总奖励: {total_reward:.1f}")
        print(f"  总步数: {steps}")
        print(f"  结果: {result_info['result']}")
        if result_info['landing_error'] is not None:
            print(f"  着陆误差: {result_info['landing_error']:.3f}")
        if result_info['landing_speed'] is not None:
            print(f"  着陆速度: {result_info['landing_speed']:.3f}")

        return {
            'reward': total_reward,
            'steps': steps,
            'result': result_info['result']
        }

    def _analyze_landing_result(self, final_obs, reward):
        """
        分析着陆结果
        """
        x, y = final_obs[0], final_obs[1]
        vx, vy = final_obs[2], final_obs[3]
        angle = final_obs[4]
        left_leg = final_obs[6]
        right_leg = final_obs[7]

        result_info = {
            'result': 'unknown',
            'landing_error': None,
            'landing_speed': None
        }

        # 检查是否成功着陆
        if left_leg > 0 and right_leg > 0 and abs(y) < 0.1:
            result_info['result'] = 'success'
            result_info['landing_error'] = abs(x)
            result_info['landing_speed'] = np.sqrt(vx ** 2 + vy ** 2)
        elif reward < -100:  # 奖励很低通常意味着坠毁
            result_info['result'] = 'crash'
        else:
            result_info['result'] = 'out_of_bounds'

        return result_info

    def _display_final_stats(self):
        """
        显示最终统计信息
        """
        print("\n" + "=" * 60)
        print("演示统计摘要")
        print("=" * 60)

        total = self.demo_stats['total_demos']
        if total == 0:
            print("没有完成任何演示")
            return

        print(f"总演示次数: {total}")
        print(
            f"成功着陆: {self.demo_stats['successful_landings']} ({self.demo_stats['successful_landings'] / total * 100:.1f}%)")
        print(f"坠毁: {self.demo_stats['crashes']} ({self.demo_stats['crashes'] / total * 100:.1f}%)")
        print(f"飞出边界: {self.demo_stats['out_of_bounds']} ({self.demo_stats['out_of_bounds'] / total * 100:.1f}%)")
        print(f"平均奖励: {self.demo_stats['total_reward'] / total:.1f}")
        print(f"平均步数: {self.demo_stats['total_steps'] / total:.1f}")

    def interactive_demo(self):
        """
        交互式演示模式
        """
        print("\n" + "=" * 60)
        print("交互式演示模式")
        print("=" * 60)
        print("\n命令:")
        print("  r - 重置环境")
        print("  s - 单步执行")
        print("  a - 自动运行直到结束")
        print("  q - 退出")

        obs, _ = self.env.reset()
        done = False

        while True:
            self.env.render()

            command = input("\n输入命令 (r/s/a/q): ").strip().lower()

            if command == 'q':
                print("退出交互模式")
                break
            elif command == 'r':
                obs, _ = self.env.reset()
                done = False
                print("环境已重置")
                continue
            elif command == 's':
                if done:
                    print("演示已结束，按 'r' 重置")
                    continue

                # 执行一步
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = self.env.step(action)

                print(f"动作: {action}, 奖励: {reward:.3f}")
                print(f"位置: ({obs[0]:.3f}, {obs[1]:.3f})")
                print(f"速度: ({obs[2]:.3f}, {obs[3]:.3f})")
                print(f"角度: {obs[4]:.3f}")

                done = terminated or truncated
                if done:
                    print("演示结束!")

            elif command == 'a':
                if done:
                    print("演示已结束，按 'r' 重置")
                    continue

                print("自动运行中... (按 Ctrl+C 中断)")
                try:
                    while not done:
                        self.env.render()
                        action, _ = self.model.predict(obs, deterministic=True)
                        obs, reward, terminated, truncated, info = self.env.step(action)
                        time.sleep(0.05)
                        done = terminated or truncated

                    print("自动运行完成!")
                except KeyboardInterrupt:
                    print("\n自动运行被中断")

        self.env.close()


def main():
    """
    主函数
    """
    try:
        # 创建演示实例
        demo = LunarLanderDemo()

        # 选择演示模式
        print("\n请选择演示模式:")
        print("1. 自动演示 (推荐)")
        print("2. 交互式演示")

        choice = input("\n输入选择 (1 或 2): ").strip()

        if choice == '2':
            # 交互式演示
            demo.interactive_demo()
        else:
            # 自动演示
            num_episodes = input("输入演示次数 (默认 5): ").strip()
            num_episodes = int(num_episodes) if num_episodes.isdigit() else 5

            demo.run_demo(num_episodes=num_episodes)

    except FileNotFoundError as e:
        print(f"\n错误: {str(e)}")
        print("\n请先运行训练脚本: python train_agent.py")
    except Exception as e:
        print(f"\n发生错误: {str(e)}")


if __name__ == "__main__":
    main()