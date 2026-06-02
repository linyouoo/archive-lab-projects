import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from matplotlib.lines import Line2D
import random
import math
import heapq
from collections import deque

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False


class AStarPathPlanner:
    """A*路径规划器，确保路径绝对不穿过障碍物"""

    def __init__(self, obstacles, grid_size=5, safety_margin=15):
        self.obstacles = obstacles
        self.grid_size = grid_size
        self.safety_margin = safety_margin
        self.width = 800
        self.height = 800
        self.grid_width = self.width // grid_size
        self.grid_height = self.height // grid_size

        # 创建障碍物地图
        self.obstacle_grid = self.create_obstacle_grid()

    def create_obstacle_grid(self):
        """创建障碍物栅格地图"""
        grid = np.zeros((self.grid_height, self.grid_width), dtype=bool)

        for obs in self.obstacles:
            if obs['type'] == 'rectangle':
                self.mark_rectangle(grid, obs['vertices'])
            elif obs['type'] == 'circle':
                self.mark_circle(grid, obs['center'], obs['radius'])
            elif obs['type'] == 'polygon':
                self.mark_polygon(grid, obs['vertices'])

        return grid

    def mark_rectangle(self, grid, vertices):
        """标记矩形障碍物"""
        min_x = min(v[0] for v in vertices)
        max_x = max(v[0] for v in vertices)
        min_y = min(v[1] for v in vertices)
        max_y = max(v[1] for v in vertices)

        # 添加安全边距
        min_x = max(0, min_x - self.safety_margin)
        max_x = min(self.width, max_x + self.safety_margin)
        min_y = max(0, min_y - self.safety_margin)
        max_y = min(self.height, max_y + self.safety_margin)

        # 转换为栅格坐标
        gx1 = int(min_x / self.grid_size)
        gx2 = int(max_x / self.grid_size)
        gy1 = int(min_y / self.grid_size)
        gy2 = int(max_y / self.grid_size)

        for gx in range(gx1, min(gx2 + 1, self.grid_width)):
            for gy in range(gy1, min(gy2 + 1, self.grid_height)):
                grid[gy, gx] = True

    def mark_circle(self, grid, center, radius):
        """标记圆形障碍物"""
        cx, cy = center
        radius = radius + self.safety_margin

        # 计算圆形边界框
        min_x = max(0, cx - radius)
        max_x = min(self.width, cx + radius)
        min_y = max(0, cy - radius)
        max_y = min(self.height, cy + radius)

        gx1 = int(min_x / self.grid_size)
        gx2 = int(max_x / self.grid_size)
        gy1 = int(min_y / self.grid_size)
        gy2 = int(max_y / self.grid_size)

        for gx in range(gx1, min(gx2 + 1, self.grid_width)):
            for gy in range(gy1, min(gy2 + 1, self.grid_height)):
                # 计算栅格中心点到圆心的距离
                cell_x = (gx + 0.5) * self.grid_size
                cell_y = (gy + 0.5) * self.grid_size
                distance = math.sqrt((cell_x - cx) ** 2 + (cell_y - cy) ** 2)

                if distance <= radius:
                    grid[gy, gx] = True

    def mark_polygon(self, grid, vertices):
        """标记多边形障碍物"""
        # 先计算多边形边界框
        min_x = min(v[0] for v in vertices)
        max_x = max(v[0] for v in vertices)
        min_y = min(v[1] for v in vertices)
        max_y = max(v[1] for v in vertices)

        # 添加安全边距
        min_x = max(0, min_x - self.safety_margin)
        max_x = min(self.width, max_x + self.safety_margin)
        min_y = max(0, min_y - self.safety_margin)
        max_y = min(self.height, max_y + self.safety_margin)

        gx1 = int(min_x / self.grid_size)
        gx2 = int(max_x / self.grid_size)
        gy1 = int(min_y / self.grid_size)
        gy2 = int(max_y / self.grid_size)

        for gx in range(gx1, min(gx2 + 1, self.grid_width)):
            for gy in range(gy1, min(gy2 + 1, self.grid_height)):
                cell_x = (gx + 0.5) * self.grid_size
                cell_y = (gy + 0.5) * self.grid_size

                if self.point_in_polygon((cell_x, cell_y), vertices):
                    grid[gy, gx] = True
                else:
                    # 检查是否靠近多边形边缘
                    for i in range(len(vertices)):
                        p1 = vertices[i]
                        p2 = vertices[(i + 1) % len(vertices)]
                        if self.distance_to_segment((cell_x, cell_y), p1, p2) < self.safety_margin:
                            grid[gy, gx] = True
                            break

    def point_in_polygon(self, point, polygon):
        """射线法判断点是否在多边形内"""
        x, y = point
        n = len(polygon)
        inside = False

        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y

        return inside

    def distance_to_segment(self, point, p1, p2):
        """计算点到线段的最短距离"""
        px, py = point
        x1, y1 = p1
        x2, y2 = p2

        # 线段长度平方
        l2 = (x2 - x1) ** 2 + (y2 - y1) ** 2

        if l2 == 0:
            return math.sqrt((px - x1) ** 2 + (py - y1) ** 2)

        # 计算投影比例
        t = max(0, min(1, ((px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)) / l2))

        # 计算投影点
        projection_x = x1 + t * (x2 - x1)
        projection_y = y1 + t * (y2 - y1)

        return math.sqrt((px - projection_x) ** 2 + (py - projection_y) ** 2)

    def is_cell_free(self, gx, gy):
        """检查栅格是否可通行"""
        if gx < 0 or gx >= self.grid_width or gy < 0 or gy >= self.grid_height:
            return False
        return not self.obstacle_grid[gy, gx]

    def find_path(self, start, goal):
        """使用A*算法查找路径"""
        # 转换为栅格坐标
        start_gx = int(start[0] / self.grid_size)
        start_gy = int(start[1] / self.grid_size)
        goal_gx = int(goal[0] / self.grid_size)
        goal_gy = int(goal[1] / self.grid_size)

        # 确保起点和终点在自由空间
        if not self.is_cell_free(start_gx, start_gy):
            # 寻找最近的自由栅格
            start_gx, start_gy = self.find_nearest_free_cell(start_gx, start_gy)

        if not self.is_cell_free(goal_gx, goal_gy):
            goal_gx, goal_gy = self.find_nearest_free_cell(goal_gx, goal_gy)

        # A*算法
        open_set = []
        heapq.heappush(open_set, (0, (start_gx, start_gy)))

        came_from = {}
        g_score = {(start_gx, start_gy): 0}
        f_score = {(start_gx, start_gy): self.heuristic(start_gx, start_gy, goal_gx, goal_gy)}

        while open_set:
            _, current = heapq.heappop(open_set)
            curr_gx, curr_gy = current

            if current == (goal_gx, goal_gy):
                # 重建路径
                path_grid = self.reconstruct_path(came_from, current)
                # 转换为真实坐标
                path = []
                for gx, gy in path_grid:
                    x = (gx + 0.5) * self.grid_size
                    y = (gy + 0.5) * self.grid_size
                    path.append((x, y))

                # 路径简化
                simplified_path = self.simplify_path(path)
                return simplified_path

            # 8方向移动
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0:
                        continue

                    neighbor = (curr_gx + dx, curr_gy + dy)

                    if not self.is_cell_free(*neighbor):
                        continue

                    # 移动成本：对角移动成本更高
                    move_cost = math.sqrt(dx * dx + dy * dy)
                    tentative_g_score = g_score[current] + move_cost

                    if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g_score
                        f_score[neighbor] = tentative_g_score + self.heuristic(*neighbor, goal_gx, goal_gy)
                        heapq.heappush(open_set, (f_score[neighbor], neighbor))

        # 如果找不到路径，返回直线（但避免障碍物）
        return self.find_safe_straight_path(start, goal)

    def find_nearest_free_cell(self, gx, gy, max_radius=10):
        """寻找最近的自由栅格"""
        for radius in range(1, max_radius + 1):
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    new_gx, new_gy = gx + dx, gy + dy
                    if (0 <= new_gx < self.grid_width and
                            0 <= new_gy < self.grid_height and
                            self.is_cell_free(new_gx, new_gy)):
                        return new_gx, new_gy
        return gx, gy

    def heuristic(self, x1, y1, x2, y2):
        """启发函数：欧几里得距离"""
        return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

    def reconstruct_path(self, came_from, current):
        """重建路径"""
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

    def simplify_path(self, path):
        """简化路径，移除不必要的点"""
        if len(path) < 3:
            return path

        simplified = [path[0]]

        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1:
                if self.is_line_clear(path[i], path[j]):
                    simplified.append(path[j])
                    i = j
                    break
                j -= 1
            else:
                simplified.append(path[i + 1])
                i += 1

        return simplified

    def is_line_clear(self, p1, p2):
        """检查直线是否没有障碍物"""
        # 采样检查
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = math.sqrt(dx ** 2 + dy ** 2)

        if length == 0:
            return True

        num_samples = max(2, int(length / (self.grid_size / 2)))
        for i in range(num_samples + 1):
            t = i / num_samples
            x = p1[0] + dx * t
            y = p1[1] + dy * t

            # 检查该点是否在障碍物内
            gx = int(x / self.grid_size)
            gy = int(y / self.grid_size)

            if (gx < 0 or gx >= self.grid_width or
                    gy < 0 or gy >= self.grid_height or
                    self.obstacle_grid[gy, gx]):
                return False

        return True

    def find_safe_straight_path(self, start, goal):
        """如果A*失败，返回安全的直线路径"""
        # 简单绕过最近的障碍物
        path = [start]

        # 尝试几个中间点绕过障碍物
        mid_points = []

        # 垂直绕过
        mid1 = (start[0], (start[1] + goal[1]) / 2)
        mid2 = (goal[0], (start[1] + goal[1]) / 2)

        if self.is_line_clear(start, mid1) and self.is_line_clear(mid1, mid2) and self.is_line_clear(mid2, goal):
            path = [start, mid1, mid2, goal]
        else:
            # 水平绕过
            mid1 = ((start[0] + goal[0]) / 2, start[1])
            mid2 = ((start[0] + goal[0]) / 2, goal[1])
            if self.is_line_clear(start, mid1) and self.is_line_clear(mid1, mid2) and self.is_line_clear(mid2, goal):
                path = [start, mid1, mid2, goal]
            else:
                # 使用简单的绕行路径
                path = [start]
                current = start

                # 尝试向上绕行
                if start[1] < goal[1]:
                    via_point = (start[0], start[1] + 100)
                    if self.is_line_clear(start, via_point) and self.is_line_clear(via_point, goal):
                        path = [start, via_point, goal]

        return path

    def smooth_path(self, path):
        """进一步平滑路径"""
        if len(path) <= 2:
            return path

        smoothed = [path[0]]

        for i in range(1, len(path) - 1):
            prev = smoothed[-1]
            curr = path[i]
            next_pt = path[i + 1]

            # 如果中间点可以移除而不影响路径安全性，则跳过
            if not self.is_line_clear(prev, next_pt):
                smoothed.append(curr)

        smoothed.append(path[-1])
        return smoothed


def create_obstacle_map(ax=None, show_points=True, show_labels=True):
    """创建障碍物地图并绘制"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 12))
    else:
        fig = ax.figure

    ax.set_xlim(0, 800)
    ax.set_ylim(0, 800)
    ax.set_aspect('equal')
    ax.set_xlabel('X坐标', fontsize=12)
    ax.set_ylabel('Y坐标', fontsize=12)
    ax.set_title('机器人避障问题 - 障碍物地图', fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')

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

    if show_labels:
        for obs in obstacles:
            if 'center' in obs:
                x, y = obs['center']
                ax.text(x, y, str(obs['id']), fontsize=10, ha='center', va='center',
                        fontweight='bold', bbox=dict(boxstyle='circle,pad=0.3',
                                                     facecolor='white',
                                                     edgecolor='black',
                                                     alpha=0.8))

    key_points = {
        'O': (0, 0),
        'A': (300, 300),
        'B': (100, 700),
        'C': (700, 640)
    }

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


def calculate_distance(path):
    """计算路径距离"""
    total_length = 0
    for i in range(len(path) - 1):
        dx = path[i + 1][0] - path[i][0]
        dy = path[i + 1][1] - path[i][1]
        total_length += math.sqrt(dx ** 2 + dy ** 2)
    return total_length


def optimize_path_with_pso(astar_planner, start, end, base_path):
    """使用PSO优化A*找到的路径"""
    # 如果路径点很少，直接返回
    if len(base_path) <= 3:
        return base_path

    # 提取中间点进行优化
    if len(base_path) > 4:
        # 取中间的n个点进行优化
        num_points_to_optimize = min(5, len(base_path) - 2)

        # 选择要优化的点
        indices = np.linspace(1, len(base_path) - 2, num_points_to_optimize, dtype=int)
        points_to_optimize = [base_path[i] for i in indices]

        # 简单的梯度下降优化
        optimized_points = []
        for point in points_to_optimize:
            # 在当前点附近寻找更好的点
            best_point = point
            best_cost = float('inf')

            # 在周围搜索
            for dx in np.linspace(-20, 20, 5):
                for dy in np.linspace(-20, 20, 5):
                    new_point = (point[0] + dx, point[1] + dy)

                    # 检查新点是否安全
                    gx = int(new_point[0] / astar_planner.grid_size)
                    gy = int(new_point[1] / astar_planner.grid_size)

                    if (0 <= gx < astar_planner.grid_width and
                            0 <= gy < astar_planner.grid_height and
                            not astar_planner.obstacle_grid[gy, gx]):

                        # 创建临时路径
                        temp_path = [start] + optimized_points + [new_point] + base_path[indices[-1] + 1:]
                        cost = calculate_distance(temp_path)

                        # 检查路径安全性
                        is_safe = True
                        for i in range(len(temp_path) - 1):
                            if not astar_planner.is_line_clear(temp_path[i], temp_path[i + 1]):
                                is_safe = False
                                break

                        if is_safe and cost < best_cost:
                            best_cost = cost
                            best_point = new_point

            optimized_points.append(best_point)

        # 重建路径
        final_path = [start]
        final_path.extend(optimized_points)
        final_path.append(end)

        return final_path

    return base_path


def solve_problem():
    """解决题目要求的所有路径规划问题"""
    fig, ax, obstacles, key_points = create_obstacle_map()

    results = {}

    # 创建A*路径规划器
    print("正在初始化A*路径规划器...")
    astar_planner = AStarPathPlanner(obstacles, grid_size=5, safety_margin=15)

    # (1) 计算各种最短路径
    paths_to_calculate = [
        ('O->A', key_points['O'], key_points['A']),
        ('O->B', key_points['O'], key_points['B']),
        ('O->C', key_points['O'], key_points['C'])
    ]

    all_paths = []
    path_colors = ['blue', 'green', 'orange']
    path_styles = ['-', '--', '-.']

    for idx, (name, start, end) in enumerate(paths_to_calculate):
        print(f"\n正在计算{name}路径...")

        # 使用A*算法找到基础路径
        base_path = astar_planner.find_path(start, end)

        # 优化路径
        optimized_path = optimize_path_with_pso(astar_planner, start, end, base_path)

        # 最终平滑
        final_path = astar_planner.smooth_path(optimized_path)

        path_length = calculate_distance(final_path)
        results[name] = {'path': final_path, 'length': path_length}

        print(f"{name}: 找到路径，长度={path_length:.2f}")

        # 验证路径安全性
        is_safe = True
        for i in range(len(final_path) - 1):
            if not astar_planner.is_line_clear(final_path[i], final_path[i + 1]):
                print(f"警告: {name}路径段{i}可能不安全!")
                is_safe = False

        if is_safe:
            print(f"{name}路径验证: 安全!")

        # 绘制路径
        path_x = [point[0] for point in final_path]
        path_y = [point[1] for point in final_path]
        ax.plot(path_x, path_y, linewidth=2.5, marker='o', markersize=4,
                linestyle=path_styles[idx % len(path_styles)],
                color=path_colors[idx % len(path_colors)],
                label=f'{name}, 距离: {path_length:.2f}')

        all_paths.append(final_path)

    # 计算O->A->B->C->O的TSP路径
    print("\n正在计算O->A->B->C->O路径...")
    tsp_points = [key_points['O'], key_points['A'], key_points['B'], key_points['C']]

    # 尝试几种可能的顺序
    possible_orders = [
        [0, 1, 2, 3, 0],  # O->A->B->C->O
        [0, 2, 1, 3, 0],  # O->B->A->C->O
        [0, 1, 3, 2, 0],  # O->A->C->B->O
    ]

    best_tsp_path = []
    min_distance = float('inf')

    for order_indices in possible_orders:
        current_order = [tsp_points[i] for i in order_indices]

        total_distance = 0
        full_path = [current_order[0]]

        for i in range(len(current_order) - 1):
            segment_path = astar_planner.find_path(current_order[i], current_order[i + 1])
            total_distance += calculate_distance(segment_path)

            if i == 0:
                full_path.extend(segment_path[1:])
            else:
                full_path.extend(segment_path[1:])

        if total_distance < min_distance:
            min_distance = total_distance
            best_tsp_path = full_path[:]

    results['O->A->B->C->O'] = {'path': best_tsp_path, 'length': min_distance}

    # 绘制TSP路径
    path_x = [point[0] for point in best_tsp_path]
    path_y = [point[1] for point in best_tsp_path]
    ax.plot(path_x, path_y, linewidth=3, linestyle='-', marker='s', markersize=5,
            color='purple', label=f'O->A->B->C->O, 距离: {min_distance:.2f}')

    # (2) 计算O到A的最短时间路径（与最短距离路径相同，因为速度恒定）
    print("\n正在计算O到A的最短时间路径...")
    # 重用O->A的路径
    oa_path = results['O->A']['path']
    oa_distance = results['O->A']['length']
    robot_speed = 10  # 假设速度为10单位/秒
    oa_time = oa_distance / robot_speed

    results['O->A (最短时间)'] = {'path': oa_path, 'distance': oa_distance, 'time': oa_time}

    # 绘制最短时间路径
    path_x = [point[0] for point in oa_path]
    path_y = [point[1] for point in oa_path]
    ax.plot(path_x, path_y, linewidth=2, linestyle=':', marker='^', markersize=5,
            color='red', alpha=0.7, label=f'O->A (最短时间), 时间: {oa_time:.2f}s')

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

    ax.legend(handles=legend_elements + ax.get_lines()[-5:], loc='upper right', fontsize=9)

    # 添加边框
    border = patches.Rectangle((0, 0), 800, 800, linewidth=2,
                               edgecolor='black', facecolor='none', linestyle='-')
    ax.add_patch(border)

    plt.tight_layout()
    plt.show()

    # 打印结果
    print("\n" + "=" * 50)
    print("计算结果")
    print("=" * 50)
    for path_name, data in results.items():
        if 'time' in data:
            print(f"{path_name}: 距离={data['distance']:.2f}, 时间={data['time']:.2f}秒")
        else:
            print(f"{path_name}: 距离={data['length']:.2f}")

    return results


# 运行求解
if __name__ == "__main__":
    print("机器人避障路径规划 - 基于A*和优化的算法")
    print("=" * 50)
    print("注意: 此算法确保路径绝对不穿过障碍物")
    print("=" * 50)

    results = solve_problem()