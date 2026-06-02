import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib
import numpy as np
from matplotlib.lines import Line2D
import os


# 设置中文字体支持
def set_chinese_font():
    """
    设置中文字体支持，解决中文显示问题
    """
    # 尝试使用系统中已有的中文字体
    font_names = [
        'SimHei',  # 黑体
        'Microsoft YaHei',  # 微软雅黑
        'SimSun',  # 宋体
        'FangSong',  # 仿宋
        'KaiTi',  # 楷体
        'STHeiti',  # 华文黑体
        'STSong',  # 华文宋体
        'WenQuanYi Zen Hei',  # 文泉驿正黑
        'DejaVu Sans',  # 备用字体
    ]

    for font_name in font_names:
        try:
            # 设置字体
            plt.rcParams['font.sans-serif'] = [font_name]
            plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号
            print(f"已设置字体: {font_name}")
            return True
        except:
            continue

    print("警告: 未找到合适的中文字体，将使用默认字体")
    return False


# 在程序开始处调用
set_chinese_font()


def create_obstacle_map(ax=None, show_points=True, show_labels=True):
    """
    创建障碍物地图并绘制

    参数:
    ax: matplotlib坐标轴对象，如果为None则创建新的图形
    show_points: 是否显示关键点O, A, B, C
    show_labels: 是否显示障碍物编号

    返回:
    fig, ax: 图形和坐标轴对象
    obstacles: 包含所有障碍物信息的字典列表
    """

    # 如果没有提供坐标轴，创建新的图形
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 12))
    else:
        fig = ax.figure

    # 设置坐标轴范围
    ax.set_xlim(0, 800)
    ax.set_ylim(0, 800)
    ax.set_aspect('equal')
    ax.set_xlabel('X坐标', fontsize=12)
    ax.set_ylabel('Y坐标', fontsize=12)
    ax.set_title('机器人避障问题 - 障碍物地图', fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')

    # 存储所有障碍物信息
    obstacles = []

    # 1. 正方形 (300, 400), 边长200
    square1 = patches.Rectangle((300, 400), 200, 200, linewidth=1.5,
                                edgecolor='black', facecolor='lightgray', alpha=0.7)
    ax.add_patch(square1)
    obstacles.append({
        'id': 1,
        'name': '正方形',
        'type': 'rectangle',
        'vertices': [(300, 400), (500, 400), (500, 600), (300, 600)],
        'center': (400, 500),
        'patch': square1
    })

    # 2. 圆形 (550, 450), 半径70
    circle = patches.Circle((550, 450), 70, linewidth=1.5,
                            edgecolor='black', facecolor='lightgray', alpha=0.7)
    ax.add_patch(circle)
    obstacles.append({
        'id': 2,
        'name': '圆形',
        'type': 'circle',
        'center': (550, 450),
        'radius': 70,
        'patch': circle
    })

    # 3. 平行四边形 (360, 240), 底边长140，左上顶点(400, 330)
    para1_vertices = [(360, 240), (500, 240), (540, 330), (400, 330)]
    para1 = patches.Polygon(para1_vertices, closed=True, linewidth=1.5,
                            edgecolor='black', facecolor='lightgray', alpha=0.7)
    ax.add_patch(para1)
    obstacles.append({
        'id': 3,
        'name': '平行四边形',
        'type': 'polygon',
        'vertices': para1_vertices,
        'center': ((360 + 540) / 2, (240 + 330) / 2),
        'patch': para1
    })

    # 4. 三角形 (280, 100), 上顶点(345, 210), 右下(410, 100)
    triangle1_vertices = [(280, 100), (410, 100), (345, 210)]
    triangle1 = patches.Polygon(triangle1_vertices, closed=True, linewidth=1.5,
                                edgecolor='black', facecolor='lightgray', alpha=0.7)
    ax.add_patch(triangle1)
    obstacles.append({
        'id': 4,
        'name': '三角形',
        'type': 'polygon',
        'vertices': triangle1_vertices,
        'center': ((280 + 410 + 345) / 3, (100 + 100 + 210) / 3),
        'patch': triangle1
    })

    # 5. 正方形 (80, 60), 边长150
    square2 = patches.Rectangle((80, 60), 150, 150, linewidth=1.5,
                                edgecolor='black', facecolor='lightgray', alpha=0.7)
    ax.add_patch(square2)
    obstacles.append({
        'id': 5,
        'name': '正方形',
        'type': 'rectangle',
        'vertices': [(80, 60), (230, 60), (230, 210), (80, 210)],
        'center': (155, 135),
        'patch': square2
    })

    # 6. 三角形 (60, 300), 上顶点(150, 435), 右下(235, 300)
    triangle2_vertices = [(60, 300), (235, 300), (150, 435)]
    triangle2 = patches.Polygon(triangle2_vertices, closed=True, linewidth=1.5,
                                edgecolor='black', facecolor='lightgray', alpha=0.7)
    ax.add_patch(triangle2)
    obstacles.append({
        'id': 6,
        'name': '三角形',
        'type': 'polygon',
        'vertices': triangle2_vertices,
        'center': ((60 + 235 + 150) / 3, (300 + 300 + 435) / 3),
        'patch': triangle2
    })

    # 7. 长方形 (0, 470), 长220，宽60
    rect1 = patches.Rectangle((0, 470), 220, 60, linewidth=1.5,
                              edgecolor='black', facecolor='lightgray', alpha=0.7)
    ax.add_patch(rect1)
    obstacles.append({
        'id': 7,
        'name': '长方形',
        'type': 'rectangle',
        'vertices': [(0, 470), (220, 470), (220, 530), (0, 530)],
        'center': (110, 500),
        'patch': rect1
    })

    # 8. 平行四边形 (150, 600), 底边长90，左上顶点(180, 680)
    para2_vertices = [(150, 600), (240, 600), (270, 680), (180, 680)]
    para2 = patches.Polygon(para2_vertices, closed=True, linewidth=1.5,
                            edgecolor='black', facecolor='lightgray', alpha=0.7)
    ax.add_patch(para2)
    obstacles.append({
        'id': 8,
        'name': '平行四边形',
        'type': 'polygon',
        'vertices': para2_vertices,
        'center': ((150 + 270) / 2, (600 + 680) / 2),
        'patch': para2
    })

    # 9. 长方形 (370, 680), 长60，宽120
    rect2 = patches.Rectangle((370, 680), 60, 120, linewidth=1.5,
                              edgecolor='black', facecolor='lightgray', alpha=0.7)
    ax.add_patch(rect2)
    obstacles.append({
        'id': 9,
        'name': '长方形',
        'type': 'rectangle',
        'vertices': [(370, 680), (430, 680), (430, 800), (370, 800)],
        'center': (400, 740),
        'patch': rect2
    })

    # 10. 正方形 (540, 600), 边长130
    square3 = patches.Rectangle((540, 600), 130, 130, linewidth=1.5,
                                edgecolor='black', facecolor='lightgray', alpha=0.7)
    ax.add_patch(square3)
    obstacles.append({
        'id': 10,
        'name': '正方形',
        'type': 'rectangle',
        'vertices': [(540, 600), (670, 600), (670, 730), (540, 730)],
        'center': (605, 665),
        'patch': square3
    })

    # 11. 正方形 (640, 520), 边长80
    square4 = patches.Rectangle((640, 520), 80, 80, linewidth=1.5,
                                edgecolor='black', facecolor='lightgray', alpha=0.7)
    ax.add_patch(square4)
    obstacles.append({
        'id': 11,
        'name': '正方形',
        'type': 'rectangle',
        'vertices': [(640, 520), (720, 520), (720, 600), (640, 600)],
        'center': (680, 560),
        'patch': square4
    })

    # 12. 长方形 (500, 140), 长300，宽60
    rect3 = patches.Rectangle((500, 140), 300, 60, linewidth=1.5,
                              edgecolor='black', facecolor='lightgray', alpha=0.7)
    ax.add_patch(rect3)
    obstacles.append({
        'id': 12,
        'name': '长方形',
        'type': 'rectangle',
        'vertices': [(500, 140), (800, 140), (800, 200), (500, 200)],
        'center': (650, 170),
        'patch': rect3
    })

    # 显示障碍物编号
    if show_labels:
        for obs in obstacles:
            if 'center' in obs:
                x, y = obs['center']
                ax.text(x, y, str(obs['id']), fontsize=10, ha='center', va='center',
                        fontweight='bold', bbox=dict(boxstyle='circle,pad=0.3',
                                                     facecolor='white',
                                                     edgecolor='black',
                                                     alpha=0.8))

    # 关键点
    key_points = {
        'O': (0, 0),
        'A': (300, 300),
        'B': (100, 700),
        'C': (700, 640)
    }

    # 显示关键点
    if show_points:
        colors = ['red', 'blue', 'green', 'orange']
        for i, (label, (x, y)) in enumerate(key_points.items()):
            color = colors[i % len(colors)]
            ax.plot(x, y, 'o', markersize=10, markeredgecolor='black',
                    markerfacecolor=color, markeredgewidth=1.5)
            ax.text(x + 15, y + 15, f'{label}({x},{y})', fontsize=11,
                    fontweight='bold', color=color,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                              edgecolor=color, alpha=0.8))

    return fig, ax, obstacles, key_points


def plot_obstacles_with_points():
    """
    绘制带有障碍物和关键点的完整地图
    """
    fig, ax, obstacles, key_points = create_obstacle_map()

    # 添加图例
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='red',
               markersize=10, markeredgecolor='black', markeredgewidth=1.5,
               label='起点 O(0,0)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='blue',
               markersize=10, markeredgecolor='black', markeredgewidth=1.5,
               label='目标点 A(300,300)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='green',
               markersize=10, markeredgecolor='black', markeredgewidth=1.5,
               label='目标点 B(100,700)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='orange',
               markersize=10, markeredgecolor='black', markeredgewidth=1.5,
               label='目标点 C(700,640)'),
        patches.Patch(facecolor='lightgray', edgecolor='black', alpha=0.7,
                      label='障碍物区域')
    ]

    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

    # 添加边框
    border = patches.Rectangle((0, 0), 800, 800, linewidth=2,
                               edgecolor='black', facecolor='none', linestyle='-')
    ax.add_patch(border)

    plt.tight_layout()
    return fig, ax, obstacles, key_points


def save_obstacle_info(obstacles, key_points, filename='obstacle_info.txt'):
    """
    保存障碍物信息到文件
    """
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("机器人避障问题 - 障碍物信息\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"关键点坐标:\n")
        for label, coord in key_points.items():
            f.write(f"  {label}: {coord}\n")

        f.write(f"\n总共有 {len(obstacles)} 个障碍物\n")
        f.write("-" * 60 + "\n\n")

        for obs in obstacles:
            f.write(f"障碍物 {obs['id']}: {obs['name']}\n")
            f.write(f"  类型: {obs['type']}\n")
            if obs['type'] == 'circle':
                f.write(f"  圆心: {obs['center']}\n")
                f.write(f"  半径: {obs['radius']}\n")
            else:
                f.write(f"  顶点坐标:\n")
                for i, vertex in enumerate(obs['vertices'], 1):
                    f.write(f"    顶点{i}: {vertex}\n")
                f.write(f"  中心点: {obs['center']}\n")
            f.write("\n")


# 使用示例
if __name__ == "__main__":
    print("正在生成障碍物地图...")

    # 创建地图
    fig, ax, obstacles, key_points = plot_obstacles_with_points()

    # 显示地图
    plt.show()

    # 打印障碍物信息到控制台
    print(f"总共有 {len(obstacles)} 个障碍物")
    print(f"关键点坐标: {key_points}")

    # 保存障碍物信息到文件
    save_obstacle_info(obstacles, key_points, 'obstacle_info.txt')
    print("障碍物信息已保存到 'obstacle_info.txt'")

    # 访问单个障碍物信息示例
    print("\n障碍物1的详细信息:")
    obs1 = obstacles[0]
    print(f"名称: {obs1['name']}")
    print(f"类型: {obs1['type']}")
    print(f"顶点: {obs1['vertices']}")
    print(f"中心点: {obs1['center']}")