"""
可视化工具
绘制路径结果
"""
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
import json
import math


def visualize_paths(results_file='path_results.json'):
    """可视化所有路径"""

    # 加载结果
    with open(results_file, 'r', encoding='utf-8') as f:
        results = json.load(f)

    # 创建地图（使用原map.py中的函数）
    from map import plot_obstacles_with_points
    fig, ax, obstacles, key_points = plot_obstacles_with_points()

    # 颜色映射
    colors = {
        'O_to_A_shortest': 'red',
        'O_to_B_shortest': 'blue',
        'O_to_C_shortest': 'green',
        'O_to_A_to_B_to_C_to_O': 'purple',
        'O_to_A_optimal_time': 'orange'
    }

    # 绘制每条路径
    for path_name, result in results.items():
        if path_name not in colors:
            continue

        color = colors[path_name]

        for segment in result['segments']:
            if segment['type'] == '直线':
                # 绘制直线
                start = segment['start']
                end = segment['end']
                ax.plot([start[0], end[0]], [start[1], end[1]],
                        color=color, linewidth=2, alpha=0.7)

                # 标记起点终点
                ax.plot(start[0], start[1], 'o', color=color, markersize=4)
                ax.plot(end[0], end[1], 'o', color=color, markersize=4)

            else:  # 圆弧
                # 绘制圆弧
                center = segment['center']
                radius = segment['radius']
                start_angle = segment.get('start_angle', 0)
                end_angle = segment.get('end_angle', 0)

                # 创建圆弧补丁
                arc = patches.Arc(center, radius * 2, radius * 2,
                                  angle=0, theta1=math.degrees(start_angle),
                                  theta2=math.degrees(end_angle),
                                  color=color, linewidth=2, alpha=0.7)
                ax.add_patch(arc)

                # 标记圆心
                ax.plot(center[0], center[1], '+', color=color, markersize=6)

    # 添加图例
    legend_elements = []
    for path_name, color in colors.items():
        if path_name in results:
            # 简化显示名称
            display_name = path_name.replace('_', ' ').replace('to', '→')
            legend_elements.append(
                Line2D([0], [0], color=color, lw=2, label=display_name)
            )

    ax.legend(handles=legend_elements, loc='upper left', fontsize=9)

    # 添加标题
    ax.set_title('机器人避障路径规划结果', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.show()

    # 保存图像
    fig.savefig('path_visualization.png', dpi=300, bbox_inches='tight')
    print("路径可视化图已保存为 'path_visualization.png'")


if __name__ == "__main__":
    visualize_paths()