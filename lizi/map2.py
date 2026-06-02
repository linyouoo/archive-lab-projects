import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib
import numpy as np
from matplotlib.lines import Line2D
import os
import time
from matplotlib.animation import FuncAnimation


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


class MovingObstacle:
    """动态障碍物类"""

    def __init__(self, obstacle_id, initial_vertices, initial_center, direction, speed=5.0):
        """
        初始化动态障碍物

        参数:
        obstacle_id: 障碍物ID
        initial_vertices: 初始顶点坐标列表
        initial_center: 初始中心点
        direction: 移动方向 ('up' 或 'down')
        speed: 移动速度 (单位/秒)
        """
        self.id = obstacle_id
        self.vertices = initial_vertices
        self.center = initial_center
        self.direction = direction
        self.speed = speed  # 单位/秒
        self.dy = speed if direction == 'up' else -speed
        self.patch = None
        self.update_time = time.time()

        # 根据初始顶点计算边界
        self.x_coords = [v[0] for v in self.vertices]
        self.y_coords = [v[1] for v in self.vertices]
        self.min_y = min(self.y_coords)
        self.max_y = max(self.y_coords)

        # 移动范围限制
        self.min_limit = 0
        self.max_limit = 800

    def update_position(self, current_time):
        """更新障碍物位置"""
        delta_time = current_time - self.update_time
        distance = self.dy * delta_time

        # 更新顶点坐标
        new_vertices = []
        for x, y in self.vertices:
            new_y = y + distance

            # 检查是否超出边界
            if new_y + (self.max_y - self.min_y) > self.max_limit and self.direction == 'up':
                # 到达上边界，改变方向
                self.dy = -self.speed
                self.direction = 'down'
                distance = 0  # 重新计算距离
                break
            elif new_y < self.min_limit and self.direction == 'down':
                # 到达下边界，改变方向
                self.dy = self.speed
                self.direction = 'up'
                distance = 0  # 重新计算距离
                break

            new_vertices.append((x, new_y))

        if new_vertices:  # 如果方向没有改变
            self.vertices = new_vertices
            # 更新中心点
            self.center = (
                (self.vertices[0][0] + self.vertices[2][0]) / 2,
                (self.vertices[0][1] + self.vertices[2][1]) / 2
            )
            # 更新边界
            self.y_coords = [v[1] for v in self.vertices]
            self.min_y = min(self.y_coords)
            self.max_y = max(self.y_coords)

        self.update_time = current_time
        return self.vertices, self.center

    def get_current_info(self):
        """获取当前障碍物信息"""
        return {
            'id': self.id,
            'vertices': self.vertices,
            'center': self.center,
            'direction': self.direction,
            'speed': self.speed
        }


def create_obstacle_map(ax=None, show_points=True, show_labels=True, moving_obstacles=False):
    """
    创建障碍物地图并绘制

    参数:
    ax: matplotlib坐标轴对象，如果为None则创建新的图形
    show_points: 是否显示关键点O, A, B, C
    show_labels: 是否显示障碍物编号
    moving_obstacles: 是否创建动态障碍物

    返回:
    fig, ax: 图形和坐标轴对象
    obstacles: 包含所有障碍物信息的字典列表
    moving_obs: 动态障碍物列表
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
    moving_obs = []  # 动态障碍物列表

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
        'patch': square1,
        'moving': False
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
        'patch': circle,
        'moving': False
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
        'patch': para1,
        'moving': False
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
        'patch': triangle1,
        'moving': False
    })

    # 5. 正方形 (80, 60), 边长150 - 动态障碍物，向上移动
    square2_initial_vertices = [(80, 60), (230, 60), (230, 210), (80, 210)]
    square2_initial_center = (155, 135)

    if moving_obstacles:
        # 创建动态障碍物5
        moving_obs5 = MovingObstacle(5, square2_initial_vertices, square2_initial_center, 'up', speed=5.0)
        moving_obs.append(moving_obs5)
        # 初始位置
        square2 = patches.Rectangle((80, 60), 150, 150, linewidth=2,
                                    edgecolor='red', facecolor='lightcoral', alpha=0.8)
        moving_obs5.patch = square2
    else:
        square2 = patches.Rectangle((80, 60), 150, 150, linewidth=1.5,
                                    edgecolor='black', facecolor='lightgray', alpha=0.7)

    ax.add_patch(square2)
    obstacles.append({
        'id': 5,
        'name': '正方形(动态)',
        'type': 'rectangle',
        'vertices': square2_initial_vertices,
        'center': square2_initial_center,
        'patch': square2,
        'moving': moving_obstacles,
        'direction': 'up' if moving_obstacles else None,
        'speed': 5.0 if moving_obstacles else 0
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
        'patch': triangle2,
        'moving': False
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
        'patch': rect1,
        'moving': False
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
        'patch': para2,
        'moving': False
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
        'patch': rect2,
        'moving': False
    })

    # 10. 正方形 (540, 600), 边长130 - 动态障碍物，向下移动
    square3_initial_vertices = [(540, 600), (670, 600), (670, 730), (540, 730)]
    square3_initial_center = (605, 665)

    if moving_obstacles:
        # 创建动态障碍物10
        moving_obs10 = MovingObstacle(10, square3_initial_vertices, square3_initial_center, 'down', speed=5.0)
        moving_obs.append(moving_obs10)
        # 初始位置
        square3 = patches.Rectangle((540, 600), 130, 130, linewidth=2,
                                    edgecolor='blue', facecolor='lightblue', alpha=0.8)
        moving_obs10.patch = square3
    else:
        square3 = patches.Rectangle((540, 600), 130, 130, linewidth=1.5,
                                    edgecolor='black', facecolor='lightgray', alpha=0.7)

    ax.add_patch(square3)
    obstacles.append({
        'id': 10,
        'name': '正方形(动态)',
        'type': 'rectangle',
        'vertices': square3_initial_vertices,
        'center': square3_initial_center,
        'patch': square3,
        'moving': moving_obstacles,
        'direction': 'down' if moving_obstacles else None,
        'speed': 5.0 if moving_obstacles else 0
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
        'patch': square4,
        'moving': False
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
        'patch': rect3,
        'moving': False
    })

    # 显示障碍物编号
    if show_labels:
        for obs in obstacles:
            if 'center' in obs:
                x, y = obs['center']
                # 动态障碍物用不同颜色标记
                color = 'red' if obs['id'] == 5 else ('blue' if obs['id'] == 10 else 'black')
                ax.text(x, y, str(obs['id']), fontsize=10, ha='center', va='center',
                        fontweight='bold', color=color,
                        bbox=dict(boxstyle='circle,pad=0.3',
                                  facecolor='white',
                                  edgecolor=color,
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

    return fig, ax, obstacles, key_points, moving_obs


def plot_obstacles_with_points(moving_obstacles=False):
    """
    绘制带有障碍物和关键点的完整地图

    参数:
    moving_obstacles: 是否创建动态障碍物
    """
    fig, ax, obstacles, key_points, moving_obs = create_obstacle_map(
        show_points=True,
        show_labels=True,
        moving_obstacles=moving_obstacles
    )

    # 添加图例元素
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
                      label='静态障碍物')
    ]

    if moving_obstacles:
        legend_elements.extend([
            patches.Patch(facecolor='lightcoral', edgecolor='red', alpha=0.8,
                          label='动态障碍物5(向上)'),
            patches.Patch(facecolor='lightblue', edgecolor='blue', alpha=0.8,
                          label='动态障碍物10(向下)')
        ])

    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

    # 添加边框
    border = patches.Rectangle((0, 0), 800, 800, linewidth=2,
                               edgecolor='black', facecolor='none', linestyle='-')
    ax.add_patch(border)

    plt.tight_layout()
    return fig, ax, obstacles, key_points, moving_obs


def animate_moving_obstacles():
    """动画显示动态障碍物运动"""
    fig, ax = plt.subplots(figsize=(12, 12))

    # 创建初始地图
    fig, ax, obstacles, key_points, moving_obs = create_obstacle_map(
        ax=ax,
        show_points=True,
        show_labels=True,
        moving_obstacles=True
    )

    # 添加时间文本
    time_text = ax.text(10, 780, '时间: 0.0秒', fontsize=12, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.8))

    # 添加方向指示文本
    dir_text = ax.text(10, 750, '障碍物5: ↑ 5单位/秒\n障碍物10: ↓ 5单位/秒',
                       fontsize=10, fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.8))

    start_time = time.time()

    def update(frame):
        """更新动画帧"""
        current_time = time.time() - start_time

        # 更新动态障碍物位置
        for obs in moving_obs:
            vertices, center = obs.update_position(time.time())

            # 更新图形对象
            if obs.id == 5:
                # 障碍物5
                obs.patch.set_xy((vertices[0][0], vertices[0][1]))
            elif obs.id == 10:
                # 障碍物10
                obs.patch.set_xy((vertices[0][0], vertices[0][1]))

            # 更新障碍物编号位置
            for text in ax.texts:
                if text.get_text() == str(obs.id):
                    text.set_position(center)
                    break

        # 更新时间显示
        time_text.set_text(f'时间: {current_time:.1f}秒')

        # 更新方向显示
        dir_info = []
        for obs in moving_obs:
            arrow = '↑' if obs.direction == 'up' else '↓'
            dir_info.append(f'障碍物{obs.id}: {arrow} {obs.speed}单位/秒')
        dir_text.set_text('\n'.join(dir_info))

        return moving_obs[0].patch, moving_obs[1].patch, time_text, dir_text

    # 创建动画
    ani = FuncAnimation(fig, update, frames=200, interval=50, blit=False)

    # 添加图例
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='red',
               markersize=10, markeredgecolor='black', markeredgewidth=1.5,
               label='起点 O(0,0)'),
        patches.Patch(facecolor='lightcoral', edgecolor='red', alpha=0.8,
                      label='动态障碍物5(向上)'),
        patches.Patch(facecolor='lightblue', edgecolor='blue', alpha=0.8,
                      label='动态障碍物10(向下)'),
        patches.Patch(facecolor='lightgray', edgecolor='black', alpha=0.7,
                      label='静态障碍物')
    ]

    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

    plt.title('机器人避障问题 - 动态障碍物演示', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.show()

    return ani


def simulate_movement(duration=10, step=0.1):
    """模拟动态障碍物运动并输出位置信息"""
    print("=" * 60)
    print("动态障碍物运动模拟")
    print("=" * 60)

    # 创建动态障碍物
    obs5 = MovingObstacle(5, [(80, 60), (230, 60), (230, 210), (80, 210)], (155, 135), 'up', 5.0)
    obs10 = MovingObstacle(10, [(540, 600), (670, 600), (670, 730), (540, 730)], (605, 665), 'down', 5.0)

    print(f"模拟时长: {duration}秒")
    print(f"时间步长: {step}秒")
    print("-" * 60)

    current_time = 0
    while current_time <= duration:
        print(f"\n时间: {current_time:.1f}秒")

        # 更新障碍物5
        vertices5, center5 = obs5.update_position(time.time())
        print(f"障碍物5 - 位置: {center5}, 方向: {obs5.direction}")

        # 更新障碍物10
        vertices10, center10 = obs10.update_position(time.time())
        print(f"障碍物10 - 位置: {center10}, 方向: {obs10.direction}")

        current_time += step
        time.sleep(step)

    print("-" * 60)
    print("模拟结束")


def save_obstacle_info(obstacles, key_points, moving_obs=None, filename='obstacle_info.txt'):
    """
    保存障碍物信息到文件

    参数:
    obstacles: 静态障碍物列表
    key_points: 关键点字典
    moving_obs: 动态障碍物列表
    filename: 输出文件名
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
            f.write(f"  是否动态: {'是' if obs['moving'] else '否'}\n")

            if obs['moving']:
                f.write(f"  移动方向: {obs['direction']}\n")
                f.write(f"  移动速度: {obs['speed']} 单位/秒\n")

            if obs['type'] == 'circle':
                f.write(f"  圆心: {obs['center']}\n")
                f.write(f"  半径: {obs['radius']}\n")
            else:
                f.write(f"  顶点坐标:\n")
                for i, vertex in enumerate(obs['vertices'], 1):
                    f.write(f"    顶点{i}: {vertex}\n")
                f.write(f"  中心点: {obs['center']}\n")
            f.write("\n")

        if moving_obs:
            f.write("-" * 60 + "\n")
            f.write("动态障碍物当前状态:\n")
            for obs in moving_obs:
                info = obs.get_current_info()
                f.write(f"\n障碍物 {info['id']}:\n")
                f.write(f"  中心点: {info['center']}\n")
                f.write(f"  移动方向: {info['direction']}\n")
                f.write(f"  移动速度: {info['speed']} 单位/秒\n")


# 使用示例
if __name__ == "__main__":
    print("=" * 60)
    print("机器人避障问题 - 动态障碍物演示")
    print("=" * 60)


    print("\n2. 显示动态障碍物地图...")
    fig2, ax2, obstacles2, key_points2, moving_obs2 = plot_obstacles_with_points(moving_obstacles=True)
    plt.show()

    print("\n3. 运行动态障碍物动画演示...")
    print("注意：障碍物5(红色)向上移动，障碍物10(蓝色)向下移动")
    print("遇到边界后会自动反弹")
    ani = animate_moving_obstacles()

    # 保存障碍物信息到文件
    save_obstacle_info(obstacles2, key_points2, moving_obs2, 'dynamic_obstacle_info.txt')
    print("\n障碍物信息已保存到 'dynamic_obstacle_info.txt'")

    # 是否运行文本模拟
    response = input("\n是否要运行文本模拟？(y/n): ")
    if response.lower() == 'y':
        simulate_movement(duration=5, step=0.5)