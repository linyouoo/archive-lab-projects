"""
Lunar Lander 训练数据可视化脚本
从训练日志加载并可视化训练进度和性能指标
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path
import os
import sys
import glob
import json
from datetime import datetime
import warnings
from matplotlib import font_manager

warnings.filterwarnings('ignore')

# 设置中文字体
def setup_chinese_font():
    """设置中文字体支持"""
    try:
        # 尝试使用系统字体
        font_list = font_manager.findSystemFonts(fontpaths=None, fontext='ttf')
        chinese_fonts = [f for f in font_list if any(name in f.lower() for name in ['msyh', 'microsoft yahei', 'simhei', 'simsun'])]

        if chinese_fonts:
            font_path = chinese_fonts[0]
            font_name = font_manager.FontProperties(fname=font_path).get_name()
            matplotlib.rcParams['font.sans-serif'] = [font_name]
            matplotlib.rcParams['axes.unicode_minus'] = False
            print(f"使用字体: {font_name}")
        else:
            print("警告: 未找到中文字体，使用默认字体")
    except Exception as e:
        print(f"字体设置失败: {e}")

setup_chinese_font()


class TrainingVisualizer:
    def __init__(self, log_dir=None):
        """初始化可视化器"""
        self.log_dir = log_dir
        self.fig = None
        self.axs = None

    def find_latest_log_dir(self):
        """查找最新的日志目录"""
        log_dirs = sorted(glob.glob("logs/lunar_lander_*"), key=os.path.getmtime, reverse=True)
        if log_dirs:
            return log_dirs[0]
        return None

    def load_training_data(self):
        """加载训练数据"""
        if self.log_dir is None:
            self.log_dir = self.find_latest_log_dir()

        if not self.log_dir or not os.path.exists(self.log_dir):
            print(f"错误: 日志目录不存在: {self.log_dir}")
            return None

        print(f"使用日志目录: {self.log_dir}")

        # 检查目录内容
        self._print_directory_contents()

        # 尝试加载各种数据源
        data_sources = [
            self._load_monitor_data,
            self._load_tensorboard_data,
            self._load_evaluation_data,
            self._load_training_history,
            self._load_summary_data
        ]

        all_data = {}
        for loader in data_sources:
            data = loader()
            if data:
                all_data.update(data)

        if not all_data:
            print("警告: 未找到任何训练数据")
            return None

        return all_data

    def _print_directory_contents(self):
        """打印目录内容"""
        print("目录内容:")
        try:
            for item in sorted(os.listdir(self.log_dir)):
                item_path = os.path.join(self.log_dir, item)
                if os.path.isdir(item_path):
                    print(f"  [DIR]  {item}")
                else:
                    print(f"  [FILE] {item}")
        except Exception as e:
            print(f"读取目录失败: {e}")

    def _load_monitor_data(self):
        """加载监控数据"""
        print("\n尝试加载监控数据...")
        monitor_files = glob.glob(os.path.join(self.log_dir, "*monitor*.csv"))

        if not monitor_files:
            monitor_files = glob.glob(os.path.join(self.log_dir, "*", "*monitor*.csv"))

        all_data = []
        for file in monitor_files:
            try:
                # 跳过TensorBoard的监控文件
                if "events.out.tfevents" in file:
                    continue

                df = pd.read_csv(file, skiprows=1)
                if not df.empty:
                    all_data.append(df)
                    print(f"  加载监控文件: {os.path.basename(file)}")
            except Exception as e:
                print(f"  加载文件失败 {file}: {e}")

        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            return {'monitor': combined_df}
        else:
            print("  没有找到监控数据文件")
            return {}

    def _load_tensorboard_data(self):
        """加载TensorBoard数据"""
        print("\n尝试加载TensorBoard数据...")
        tensorboard_dirs = glob.glob(os.path.join(self.log_dir, "PPO_*"))

        if not tensorboard_dirs:
            # 检查是否有直接的events文件
            event_files = glob.glob(os.path.join(self.log_dir, "events.out.tfevents*"))
            if event_files:
                print(f"  找到TensorBoard事件文件")
                return {'tensorboard_files': event_files}
            print("  没有找到TensorBoard目录")
            return {}

        print(f"  找到TensorBoard目录: {[os.path.basename(d) for d in tensorboard_dirs]}")
        return {'tensorboard_dirs': tensorboard_dirs}

    def _load_evaluation_data(self):
        """加载评估数据"""
        print("\n尝试加载评估数据...")
        eval_files = glob.glob(os.path.join(self.log_dir, "evaluations.npz"))

        if eval_files:
            try:
                eval_data = np.load(eval_files[0], allow_pickle=True)
                print(f"  加载评估数据: {eval_files[0]}")

                # 解析评估数据
                data_dict = {}
                for key in eval_data.files:
                    data_dict[key] = eval_data[key]

                return {'evaluations': data_dict}
            except Exception as e:
                print(f"  加载评估数据失败: {e}")

        return {}

    def _load_training_history(self):
        """加载训练历史数据"""
        print("\n尝试加载训练历史数据...")

        # 检查训练历史文件
        history_files = []

        # 1. 直接的历史文件
        direct_history = glob.glob(os.path.join(self.log_dir, "*training_history*.npz"))
        history_files.extend(direct_history)

        # 2. 训练历史目录中的文件
        history_dir = os.path.join(self.log_dir, "training_history")
        if os.path.exists(history_dir):
            dir_history = glob.glob(os.path.join(history_dir, "*.npz"))
            history_files.extend(dir_history)

        if history_files:
            for file in history_files:
                try:
                    history_data = np.load(file, allow_pickle=True)
                    print(f"  加载训练历史: {os.path.basename(file)}")
                    return {'training_history': history_data}
                except Exception as e:
                    print(f"  加载训练历史失败 {file}: {e}")

        return {}

    def _load_summary_data(self):
        """加载训练摘要"""
        print("\n尝试加载训练摘要...")
        summary_files = glob.glob(os.path.join(self.log_dir, "*summary*.txt"))

        if summary_files:
            try:
                with open(summary_files[0], 'r', encoding='utf-8') as f:
                    summary_text = f.read()
                print(f"  加载训练摘要: {os.path.basename(summary_files[0])}")
                return {'summary': summary_text}
            except Exception as e:
                print(f"  加载训练摘要失败: {e}")

        return {}

    def create_visualization(self, data):
        """创建可视化图表"""
        if not data:
            print("没有数据可可视化")
            return False

        # 创建图表
        self.fig, self.axs = plt.subplots(2, 2, figsize=(15, 10))
        self.fig.suptitle('Lunar Lander 训练性能分析', fontsize=16, fontweight='bold')

        # 绘制不同类型的图表
        charts_created = 0

        if 'evaluations' in data:
            charts_created += self._plot_evaluation_data(data['evaluations'])

        if 'monitor' in data:
            charts_created += self._plot_monitor_data(data['monitor'])

        if 'training_history' in data:
            charts_created += self._plot_training_history(data['training_history'])

        if charts_created == 0:
            # 如果没有数据，显示提示信息
            self.axs[0, 0].text(0.5, 0.5, '没有足够的数据进行可视化\n\n请确保：\n1. 训练时启用了监控\n2. 训练已经完成\n3. 数据文件存在',
                               ha='center', va='center', transform=self.axs[0, 0].transAxes,
                               fontsize=12)
            self.axs[0, 0].set_axis_off()

            for ax in [self.axs[0, 1], self.axs[1, 0], self.axs[1, 1]]:
                ax.set_axis_off()

            charts_created = 1

        # 调整布局
        plt.tight_layout()

        # 保存图表
        save_path = os.path.join(self.log_dir, f"training_visualization_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n图表已保存至: {save_path}")

        return True

    def _plot_evaluation_data(self, eval_data):
        """绘制评估数据"""
        charts_created = 0

        try:
            # 检查是否有评估数据
            if 'results' in eval_data and 'timesteps' in eval_data:
                results = eval_data['results']
                timesteps = eval_data['timesteps']

                if len(results) > 0 and len(timesteps) > 0:
                    # 计算平均奖励和标准差
                    mean_rewards = []
                    std_rewards = []

                    for eval_result in results:
                        if len(eval_result) > 0:
                            mean_rewards.append(np.mean(eval_result))
                            std_rewards.append(np.std(eval_result))

                    if mean_rewards:
                        # 子图1: 评估奖励趋势
                        ax = self.axs[0, 0]
                        ax.errorbar(timesteps[:len(mean_rewards)], mean_rewards,
                                   yerr=std_rewards, fmt='o-', capsize=5,
                                   label='评估奖励')
                        ax.set_xlabel('训练步数')
                        ax.set_ylabel('平均奖励')
                        ax.set_title('评估奖励趋势')
                        ax.grid(True, alpha=0.3)
                        ax.legend()

                        # 子图2: 奖励分布
                        ax = self.axs[0, 1]
                        ax.boxplot(results, positions=range(len(results)))
                        ax.set_xlabel('评估次数')
                        ax.set_ylabel('奖励分布')
                        ax.set_title('奖励分布箱线图')
                        ax.grid(True, alpha=0.3)

                        charts_created += 2
        except Exception as e:
            print(f"绘制评估数据失败: {e}")

        return charts_created

    def _plot_monitor_data(self, monitor_df):
        """绘制监控数据"""
        charts_created = 0

        try:
            if not monitor_df.empty:
                # 子图3: 训练奖励趋势
                ax = self.axs[1, 0]

                # 检查数据列
                if 'r' in monitor_df.columns:
                    # 使用滑动平均平滑数据
                    window_size = min(50, len(monitor_df) // 10)
                    if window_size > 1:
                        smoothed_rewards = monitor_df['r'].rolling(window=window_size, center=True).mean()
                        ax.plot(monitor_df.index, smoothed_rewards, label='滑动平均', alpha=0.8)

                    ax.scatter(monitor_df.index, monitor_df['r'], alpha=0.3, s=10, label='原始数据')
                    ax.set_xlabel('回合数')
                    ax.set_ylabel('回合奖励')
                    ax.set_title('训练奖励趋势')
                    ax.grid(True, alpha=0.3)
                    ax.legend()

                    charts_created += 1

                # 子图4: 回合长度分布
                ax = self.axs[1, 1]
                if 'l' in monitor_df.columns:
                    ax.hist(monitor_df['l'], bins=30, alpha=0.7, edgecolor='black')
                    ax.set_xlabel('回合长度')
                    ax.set_ylabel('频率')
                    ax.set_title('回合长度分布')
                    ax.grid(True, alpha=0.3)

                    charts_created += 1
        except Exception as e:
            print(f"绘制监控数据失败: {e}")

        return charts_created

    def _plot_training_history(self, history_data):
        """绘制训练历史数据"""
        charts_created = 0

        try:
            # 检查数据
            if 'steps' in history_data and 'rewards' in history_data:
                steps = history_data['steps']
                rewards = history_data['rewards']

                if len(steps) > 0 and len(rewards) > 0:
                    # 使用第一个可用的子图
                    for i in range(2):
                        for j in range(2):
                            ax = self.axs[i, j]
                            if not ax.has_data():  # 检查子图是否已有数据
                                ax.plot(steps, rewards, 'b-', linewidth=2)
                                ax.set_xlabel('训练步数')
                                ax.set_ylabel('平均奖励')
                                ax.set_title('训练历史')
                                ax.grid(True, alpha=0.3)

                                # 标记最佳表现
                                if len(rewards) > 0:
                                    best_idx = np.argmax(rewards)
                                    ax.scatter(steps[best_idx], rewards[best_idx],
                                              color='red', s=100, zorder=5,
                                              label=f'最佳: {rewards[best_idx]:.1f}')
                                    ax.legend()

                                charts_created += 1
                                return charts_created
        except Exception as e:
            print(f"绘制训练历史失败: {e}")

        return charts_created

    def display_summary(self, data):
        """显示训练摘要"""
        if 'summary' in data:
            print("\n" + "="*60)
            print("训练摘要")
            print("="*60)
            print(data['summary'])

        # 显示基本统计信息
        print("\n" + "="*60)
        print("数据统计")
        print("="*60)

        for key, value in data.items():
            if key != 'summary':
                if hasattr(value, 'shape'):
                    print(f"{key}: 形状 = {value.shape}")
                elif isinstance(value, (list, tuple)):
                    print(f"{key}: 长度 = {len(value)}")
                elif isinstance(value, dict):
                    print(f"{key}: 包含 {len(value)} 个键")

    def run(self):
        """运行可视化"""
        print("\n" + "="*60)
        print("Lunar Lander 训练可视化")
        print("="*60)

        # 加载数据
        data = self.load_training_data()

        if not data:
            print("\n建议:")
            print("1. 确保训练时设置了正确的监控")
            print("2. 检查是否有TensorBoard日志")
            print("3. 运行新的训练并确保数据被记录")
            return False

        # 显示摘要
        self.display_summary(data)

        # 创建可视化
        success = self.create_visualization(data)

        if success:
            print("\n正在显示图表...")
            plt.show()
        else:
            print("\n无法创建可视化图表")

        print("\n" + "="*60)
        print("可视化完成")
        print("="*60)

        return success


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='Lunar Lander训练数据可视化')
    parser.add_argument('--log-dir', type=str, help='日志目录路径', default=None)

    args = parser.parse_args()

    # 创建可视化器
    visualizer = TrainingVisualizer(args.log_dir)

    # 运行可视化
    visualizer.run()


if __name__ == "__main__":
    main()