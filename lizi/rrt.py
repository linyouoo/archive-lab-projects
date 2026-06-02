import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from matplotlib.lines import Line2D
import random
import math
import itertools
import time
import heapq
from collections import defaultdict

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False


class PathVisualizer:
    """路径可视化类"""

    @staticmethod
    def create_obstacle_map(ax, show_points=True, show_labels=True, title="机器人避障问题"):
        """
        创建障碍物地图并绘制到指定坐标轴
        """
        ax.set_xlim(0, 800)
        ax.set_ylim(0, 800)
        ax.set_aspect('equal')
        ax.set_xlabel('X坐标', fontsize=12)
        ax.set_ylabel('Y坐标', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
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

        # 添加边框
        border = patches.Rectangle((0, 0), 800, 800, linewidth=2,
                                   edgecolor='black', facecolor='none', linestyle='-')
        ax.add_patch(border)

        return obstacles, key_points

    @staticmethod
    def plot_path(ax, path, path_info, obstacles, key_points):
        """在指定坐标轴上绘制路径"""
        if path and len(path) > 1:
            path_x = [point[0] for point in path]
            path_y = [point[1] for point in path]

            # 根据路径类型选择线型和颜色
            if 'O->A->B->C->O' in path_info['name']:
                # TSP路径用虚线
                line_style = '--'
                color = 'purple'
                marker = 's'
                label = f"{path_info['name']}: {path_info['length']:.1f}"
            elif '最短时间' in path_info['name']:
                # 最短时间路径用点划线
                line_style = '-.'
                color = 'red'
                marker = '^'
                label = f"{path_info['name']}: {path_info.get('travel_time', 0):.1f}s"
            else:
                # 普通路径用实线
                line_style = '-'
                color = 'blue'
                marker = 'o'
                label = f"{path_info['name']}: {path_info['length']:.1f}"

            ax.plot(path_x, path_y, linewidth=2.5, linestyle=line_style,
                    marker=marker, markersize=4, color=color, label=label)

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

        # 添加路径图例
        plotted_lines = []
        for line in ax.get_lines():
            if line.get_label() and not line.get_label().startswith('_'):
                plotted_lines.append(line)

        if plotted_lines:
            ax.legend(handles=legend_elements + plotted_lines, loc='upper right', fontsize=9)


class RRTStarPlanner:
    """RRT* 路径规划算法 - 保证不穿过障碍物"""

    def __init__(self, start, goal, obstacles,
                 max_nodes=2000, step_size=30, goal_bias=0.1,
                 search_radius=50):
        self.start = start
        self.goal = goal
        self.obstacles = obstacles
        self.max_nodes = max_nodes
        self.step_size = step_size
        self.goal_bias = goal_bias  # 目标偏置概率
        self.search_radius = search_radius  # 重布线半径

        # 初始化障碍物信息
        self.init_obstacle_info()

        # RRT树
        self.nodes = [start]  # 节点列表
        self.parents = {0: -1}  # 父节点索引
        self.costs = {0: 0.0}  # 从起点到每个节点的代价

        # 碰撞检测参数
        self.safety_margin = 10
        self.collision_samples = 20

        # 统计信息
        self.nodes_generated = 0
        self.collision_checks = 0

    def init_obstacle_info(self):
        """初始化障碍物信息用于快速检测"""
        self.obstacle_rects = []
        self.obstacle_circles = []
        self.obstacle_polygons = []

        for obs in self.obstacles:
            if obs['type'] == 'rectangle':
                vertices = obs['vertices']
                self.obstacle_rects.append({
                    'min_x': min(v[0] for v in vertices),
                    'max_x': max(v[0] for v in vertices),
                    'min_y': min(v[1] for v in vertices),
                    'max_y': max(v[1] for v in vertices),
                    'vertices': vertices
                })
            elif obs['type'] == 'circle':
                self.obstacle_circles.append({
                    'center': obs['center'],
                    'radius': obs['radius']
                })
            elif obs['type'] == 'polygon':
                self.obstacle_polygons.append({
                    'vertices': obs['vertices']
                })

    def is_point_in_obstacle(self, point):
        """检查点是否在障碍物内"""
        x, y = point

        # 检查矩形障碍物
        for rect in self.obstacle_rects:
            if (rect['min_x'] - self.safety_margin <= x <= rect['max_x'] + self.safety_margin and
                    rect['min_y'] - self.safety_margin <= y <= rect['max_y'] + self.safety_margin):
                # 精确检查
                if self.point_in_polygon(point, rect['vertices']):
                    return True

        # 检查圆形障碍物
        for circle in self.obstacle_circles:
            cx, cy = circle['center']
            r = circle['radius'] + self.safety_margin
            if (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2:
                return True

        # 检查多边形障碍物
        for polygon in self.obstacle_polygons:
            if self.point_in_polygon(point, polygon['vertices']):
                return True

        return False

    def point_in_polygon(self, point, vertices):
        """检查点是否在多边形内"""
        x, y = point
        n = len(vertices)
        inside = False

        for i in range(n):
            j = (i + 1) % n
            xi, yi = vertices[i]
            xj, yj = vertices[j]

            # 检查点是否在边的水平线上方，并且射线与边相交
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside

        return inside

    def is_collision_free(self, p1, p2):
        """检查线段是否与障碍物碰撞"""
        self.collision_checks += 1

        # 检查端点
        if self.is_point_in_obstacle(p1) or self.is_point_in_obstacle(p2):
            return False

        # 沿线段采样检查
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        dist = math.sqrt(dx ** 2 + dy ** 2)

        if dist == 0:
            return True

        # 计算采样步长
        steps = max(3, int(dist / 5))

        for i in range(steps + 1):
            t = i / steps
            x = p1[0] + t * dx
            y = p1[1] + t * dy

            if self.is_point_in_obstacle((x, y)):
                return False

        # 额外检查：线段与障碍物边相交
        # 检查矩形障碍物的边
        for rect in self.obstacle_rects:
            edges = [
                ((rect['min_x'], rect['min_y']), (rect['max_x'], rect['min_y'])),
                ((rect['max_x'], rect['min_y']), (rect['max_x'], rect['max_y'])),
                ((rect['min_x'], rect['max_y']), (rect['max_x'], rect['max_y'])),
                ((rect['min_x'], rect['min_y']), (rect['min_x'], rect['max_y']))
            ]

            for edge_start, edge_end in edges:
                if self.segments_intersect(p1, p2, edge_start, edge_end):
                    return False

        # 检查多边形障碍物的边
        for polygon in self.obstacle_polygons:
            vertices = polygon['vertices']
            n = len(vertices)

            for i in range(n):
                j = (i + 1) % n
                if self.segments_intersect(p1, p2, vertices[i], vertices[j]):
                    return False

        # 检查圆形障碍物（线段与圆的相交）
        for circle in self.obstacle_circles:
            if self.line_circle_intersection(p1, p2, circle['center'],
                                             circle['radius'] + self.safety_margin):
                return False

        return True

    def segments_intersect(self, p1, p2, p3, p4):
        """检查两条线段是否相交"""

        def orientation(px, py, qx, qy, rx, ry):
            val = (qy - py) * (rx - qx) - (qx - px) * (ry - qy)
            if val == 0: return 0
            return 1 if val > 0 else 2

        o1 = orientation(p1[0], p1[1], p2[0], p2[1], p3[0], p3[1])
        o2 = orientation(p1[0], p1[1], p2[0], p2[1], p4[0], p4[1])
        o3 = orientation(p3[0], p3[1], p4[0], p4[1], p1[0], p1[1])
        o4 = orientation(p3[0], p3[1], p4[0], p4[1], p2[0], p2[1])

        # 一般情况
        if o1 != o2 and o3 != o4:
            return True

        return False

    def line_circle_intersection(self, p1, p2, center, radius):
        """检查线段是否与圆相交"""
        cx, cy = center
        r = radius

        # 线段方向向量
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]

        # 线段起点到圆心的向量
        fx = p1[0] - cx
        fy = p1[1] - cy

        # 解二次方程
        a = dx * dx + dy * dy
        b = 2 * (fx * dx + fy * dy)
        c = fx * fx + fy * fy - r * r

        discriminant = b * b - 4 * a * c

        if discriminant < 0:
            return False

        discriminant = math.sqrt(discriminant)
        t1 = (-b - discriminant) / (2 * a)
        t2 = (-b + discriminant) / (2 * a)

        # 检查交点是否在线段上
        return (0 <= t1 <= 1) or (0 <= t2 <= 1)

    def distance(self, p1, p2):
        """计算两点间距离"""
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

    def find_nearest_neighbor(self, point):
        """找到最近的节点"""
        min_dist = float('inf')
        nearest_idx = 0

        for i, node in enumerate(self.nodes):
            dist = self.distance(node, point)
            if dist < min_dist:
                min_dist = dist
                nearest_idx = i

        return nearest_idx, min_dist

    def steer(self, from_point, to_point):
        """从from_point向to_point步进"""
        dist = self.distance(from_point, to_point)

        if dist <= self.step_size:
            return to_point

        # 计算方向向量并归一化
        dx = to_point[0] - from_point[0]
        dy = to_point[1] - from_point[1]

        scale = self.step_size / dist
        new_x = from_point[0] + dx * scale
        new_y = from_point[1] + dy * scale

        return (new_x, new_y)

    def find_near_nodes(self, point, radius=None):
        """找到指定半径内的所有节点"""
        if radius is None:
            radius = self.search_radius

        near_nodes = []

        for i, node in enumerate(self.nodes):
            if self.distance(node, point) <= radius:
                near_nodes.append(i)

        return near_nodes

    def choose_parent(self, new_node, near_nodes):
        """为new_node选择最优父节点"""
        best_parent = -1
        best_cost = float('inf')

        for node_idx in near_nodes:
            node = self.nodes[node_idx]

            # 检查连接是否无碰撞
            if self.is_collision_free(node, new_node):
                # 计算通过该节点到达new_node的代价
                cost = self.costs[node_idx] + self.distance(node, new_node)

                if cost < best_cost:
                    best_cost = cost
                    best_parent = node_idx

        return best_parent, best_cost

    def rewire(self, new_node_idx, near_nodes):
        """重布线：尝试通过新节点优化附近节点的路径"""
        new_node = self.nodes[new_node_idx]
        new_cost = self.costs[new_node_idx]

        for node_idx in near_nodes:
            if node_idx == new_node_idx:
                continue

            node = self.nodes[node_idx]

            # 检查从new_node到node是否无碰撞
            if self.is_collision_free(new_node, node):
                # 计算通过new_node到达node的代价
                cost_via_new = new_cost + self.distance(new_node, node)

                # 如果新路径更优，重新设置父节点
                if cost_via_new < self.costs[node_idx]:
                    self.parents[node_idx] = new_node_idx
                    self.costs[node_idx] = cost_via_new

    def plan(self):
        """执行RRT*路径规划"""
        print(f"开始RRT*路径规划")

        start_time = time.time()

        # 检查起点和终点是否在障碍物内
        if self.is_point_in_obstacle(self.start):
            print("错误: 起点在障碍物内!")
            return None

        if self.is_point_in_obstacle(self.goal):
            print("错误: 终点在障碍物内!")
            return None

        # 如果起点和终点可以直接连接，直接返回
        if self.is_collision_free(self.start, self.goal):
            print("起点和终点可以直接连接")
            return [self.start, self.goal]

        # RRT*主循环
        for i in range(self.max_nodes):
            # 生成随机点（有目标偏置）
            if random.random() < self.goal_bias:
                rand_point = self.goal
            else:
                # 在地图范围内生成随机点
                rand_point = (
                    random.uniform(0, 800),
                    random.uniform(0, 800)
                )

            # 找到最近的节点
            nearest_idx, _ = self.find_nearest_neighbor(rand_point)
            nearest_node = self.nodes[nearest_idx]

            # 从最近节点向随机点步进
            new_point = self.steer(nearest_node, rand_point)

            # 检查新路径是否无碰撞
            if self.is_collision_free(nearest_node, new_point):
                # 找到新点附近的节点
                near_nodes = self.find_near_nodes(new_point)

                # 为新点选择最优父节点
                parent_idx, new_cost = self.choose_parent(new_point, near_nodes)

                if parent_idx != -1:
                    # 添加新节点
                    new_node_idx = len(self.nodes)
                    self.nodes.append(new_point)
                    self.parents[new_node_idx] = parent_idx
                    self.costs[new_node_idx] = new_cost

                    # 重布线：尝试优化附近节点的路径
                    self.rewire(new_node_idx, near_nodes)

                    self.nodes_generated += 1

                    # 检查是否到达目标
                    if self.distance(new_point, self.goal) <= self.step_size:
                        if self.is_collision_free(new_point, self.goal):
                            # 添加目标点
                            goal_idx = len(self.nodes)
                            self.nodes.append(self.goal)
                            self.parents[goal_idx] = new_node_idx
                            self.costs[goal_idx] = new_cost + self.distance(new_point, self.goal)

                            print(f"找到路径! 生成节点数: {self.nodes_generated}")
                            break

        # 从目标点回溯构建路径
        path = self.extract_path()

        if path:
            # 优化路径
            optimized_path = self.optimize_path(path)

            elapsed_time = time.time() - start_time
            path_length = self.calculate_path_length(optimized_path)

            print(f"规划完成! 时间: {elapsed_time:.2f}s, 路径长度: {path_length:.2f}")

            return optimized_path
        else:
            print("未找到路径!")
            return None

    def extract_path(self):
        """从RRT树中提取路径"""
        # 找到离目标最近的节点
        if self.goal not in self.nodes:
            # 找到离目标最近的节点
            min_dist = float('inf')
            closest_idx = -1

            for i, node in enumerate(self.nodes):
                dist = self.distance(node, self.goal)
                if dist < min_dist and self.is_collision_free(node, self.goal):
                    min_dist = dist
                    closest_idx = i

            if closest_idx == -1:
                return None

            # 添加目标点
            goal_idx = len(self.nodes)
            self.nodes.append(self.goal)
            self.parents[goal_idx] = closest_idx
            self.costs[goal_idx] = self.costs[closest_idx] + min_dist

        # 从目标点回溯到起点
        path = []
        current_idx = len(self.nodes) - 1  # 目标点的索引

        while current_idx != -1:
            path.append(self.nodes[current_idx])
            current_idx = self.parents.get(current_idx, -1)

        # 反转路径（从起点到终点）
        path.reverse()

        return path

    def optimize_path(self, path):
        """优化路径，移除冗余节点"""
        if len(path) < 3:
            return path

        optimized = [path[0]]
        i = 0

        while i < len(path) - 1:
            # 尝试连接更远的点
            found = False
            for j in range(len(path) - 1, i, -1):
                if self.is_collision_free(path[i], path[j]):
                    optimized.append(path[j])
                    i = j
                    found = True
                    break

            if not found:
                if i + 1 < len(path):
                    optimized.append(path[i + 1])
                    i += 1
                else:
                    break

        return optimized

    def calculate_path_length(self, path):
        """计算路径长度"""
        if len(path) < 2:
            return 0

        total = 0
        for i in range(len(path) - 1):
            total += self.distance(path[i], path[i + 1])

        return total

    def is_path_safe(self, path):
        """验证路径是否安全"""
        if len(path) < 2:
            return False

        for i in range(len(path) - 1):
            if not self.is_collision_free(path[i], path[i + 1]):
                return False

        return True


def calculate_path_O_to_A():
    """计算并显示O->A路径"""
    print(f"\n{'=' * 60}")
    print("计算 O->A 路径")
    print('=' * 60)

    # 创建第一个图
    fig1, ax1 = plt.subplots(figsize=(10, 10))
    visualizer = PathVisualizer()
    obstacles, key_points = visualizer.create_obstacle_map(
        ax1, title="O→A 路径规划结果"
    )

    start_time = time.time()

    # 使用RRT*算法规划路径
    planner = RRTStarPlanner(key_points['O'], key_points['A'], obstacles,
                             max_nodes=1500, step_size=25, goal_bias=0.2)
    path = planner.plan()

    elapsed_time = time.time() - start_time

    if path:
        path_length = planner.calculate_path_length(path)
        is_safe = planner.is_path_safe(path)

        print(f"路径长度: {path_length:.2f}")
        print(f"计算时间: {elapsed_time:.2f}秒")
        print(f"安全性: {'安全' if is_safe else '有碰撞风险'}")
        print(f"路径点数: {len(path)}")

        # 绘制路径
        visualizer.plot_path(ax1, path, {
            'name': 'O→A',
            'length': path_length,
            'time': elapsed_time,
            'safe': is_safe
        }, obstacles, key_points)

        result = {
            'path': path,
            'length': path_length,
            'time': elapsed_time,
            'safe': is_safe
        }
    else:
        print("路径规划失败!")
        result = None

    plt.tight_layout()
    plt.show()

    return result


def calculate_path_O_to_B():
    """计算并显示O->B路径"""
    print(f"\n{'=' * 60}")
    print("计算 O->B 路径")
    print('=' * 60)

    # 创建第二个图
    fig2, ax2 = plt.subplots(figsize=(10, 10))
    visualizer = PathVisualizer()
    obstacles, key_points = visualizer.create_obstacle_map(
        ax2, title="O→B 路径规划结果"
    )

    start_time = time.time()

    # 使用RRT*算法规划路径
    planner = RRTStarPlanner(key_points['O'], key_points['B'], obstacles,
                             max_nodes=2000, step_size=20, goal_bias=0.15)
    path = planner.plan()

    elapsed_time = time.time() - start_time

    if path:
        path_length = planner.calculate_path_length(path)
        is_safe = planner.is_path_safe(path)

        print(f"路径长度: {path_length:.2f}")
        print(f"计算时间: {elapsed_time:.2f}秒")
        print(f"安全性: {'安全' if is_safe else '有碰撞风险'}")
        print(f"路径点数: {len(path)}")

        # 绘制路径
        visualizer.plot_path(ax2, path, {
            'name': 'O→B',
            'length': path_length,
            'time': elapsed_time,
            'safe': is_safe
        }, obstacles, key_points)

        result = {
            'path': path,
            'length': path_length,
            'time': elapsed_time,
            'safe': is_safe
        }
    else:
        print("路径规划失败!")
        result = None

    plt.tight_layout()
    plt.show()

    return result


def calculate_path_O_to_C():
    """计算并显示O->C路径"""
    print(f"\n{'=' * 60}")
    print("计算 O->C 路径")
    print('=' * 60)

    # 创建第三个图
    fig3, ax3 = plt.subplots(figsize=(10, 10))
    visualizer = PathVisualizer()
    obstacles, key_points = visualizer.create_obstacle_map(
        ax3, title="O→C 路径规划结果"
    )

    start_time = time.time()

    # 使用RRT*算法规划路径
    planner = RRTStarPlanner(key_points['O'], key_points['C'], obstacles,
                             max_nodes=2500, step_size=30, goal_bias=0.1)
    path = planner.plan()

    elapsed_time = time.time() - start_time

    if path:
        path_length = planner.calculate_path_length(path)
        is_safe = planner.is_path_safe(path)

        print(f"路径长度: {path_length:.2f}")
        print(f"计算时间: {elapsed_time:.2f}秒")
        print(f"安全性: {'安全' if is_safe else '有碰撞风险'}")
        print(f"路径点数: {len(path)}")

        # 绘制路径
        visualizer.plot_path(ax3, path, {
            'name': 'O→C',
            'length': path_length,
            'time': elapsed_time,
            'safe': is_safe
        }, obstacles, key_points)

        result = {
            'path': path,
            'length': path_length,
            'time': elapsed_time,
            'safe': is_safe
        }
    else:
        print("路径规划失败!")
        result = None

    plt.tight_layout()
    plt.show()

    return result


def calculate_path_O_to_A_to_B_to_C_to_O():
    """计算并显示O->A->B->C->O路径"""
    print(f"\n{'=' * 60}")
    print("计算 O->A->B->C->O 路径")
    print('=' * 60)

    # 创建第四个图
    fig4, ax4 = plt.subplots(figsize=(10, 10))
    visualizer = PathVisualizer()
    obstacles, key_points = visualizer.create_obstacle_map(
        ax4, title="O→A→B→C→O TSP路径规划结果"
    )

    start_time = time.time()

    tsp_points = [key_points['O'], key_points['A'], key_points['B'], key_points['C']]

    # 尝试几种顺序
    permutations = list(itertools.permutations([1, 2, 3]))
    best_path = None
    best_length = float('inf')
    best_order = None

    # 限制尝试次数
    max_permutations = min(3, len(permutations))

    for perm_idx, perm in enumerate(permutations[:max_permutations]):
        print(f"\n尝试顺序 {perm_idx + 1}: O->{''.join(['ABC'[i - 1] for i in perm])}->O")

        total_length = 0
        full_path = []
        all_safe = True

        # 按照顺序连接所有点
        points_in_order = [tsp_points[0]] + [tsp_points[i] for i in perm] + [tsp_points[0]]

        for i in range(len(points_in_order) - 1):
            start_pt = points_in_order[i]
            end_pt = points_in_order[i + 1]

            print(f"  规划段 {i + 1}: {start_pt} -> {end_pt}")

            # 为每一段规划路径
            planner = RRTStarPlanner(start_pt, end_pt, obstacles,
                                     max_nodes=1000, step_size=25, goal_bias=0.15)
            segment_path = planner.plan()

            if not segment_path:
                print(f"  段{i + 1}规划失败")
                all_safe = False
                break

            # 检查段路径安全性
            if not planner.is_path_safe(segment_path):
                print(f"  段{i + 1}路径不安全")
                all_safe = False
                break

            segment_length = planner.calculate_path_length(segment_path)
            total_length += segment_length

            # 合并路径
            if i == 0:
                full_path.extend(segment_path)
            else:
                # 避免重复点
                full_path.extend(segment_path[1:])

        if all_safe and total_length < best_length:
            best_path = full_path
            best_length = total_length
            best_order = perm
            print(f"  当前最优长度: {total_length:.2f}")

    elapsed_time = time.time() - start_time

    if best_path:
        # 验证最终路径安全性
        verifier = RRTStarPlanner(key_points['O'], key_points['O'], obstacles)
        is_safe = verifier.is_path_safe(best_path)

        if best_order:
            order_str = 'O->' + '->'.join(['ABC'[i - 1] for i in best_order]) + '->O'
            print(f"\n最优顺序: {order_str}")

        print(f"最优总长度: {best_length:.2f}")
        print(f"计算时间: {elapsed_time:.2f}秒")
        print(f"安全性: {'安全' if is_safe else '有风险'}")
        print(f"路径点数: {len(best_path)}")

        # 绘制路径
        visualizer.plot_path(ax4, best_path, {
            'name': 'O→A→B→C→O',
            'length': best_length,
            'time': elapsed_time,
            'safe': is_safe
        }, obstacles, key_points)

        result = {
            'path': best_path,
            'length': best_length,
            'time': elapsed_time,
            'safe': is_safe,
            'order': best_order
        }
    else:
        print(f"\n未找到安全路径")
        print(f"计算时间: {elapsed_time:.2f}秒")
        result = None

    plt.tight_layout()
    plt.show()

    return result


def calculate_O_to_A_shortest_time(O_to_A_result):
    """计算O->A最短时间路径（单独显示）"""
    print(f"\n{'=' * 60}")
    print("计算 O->A 最短时间路径")
    print('=' * 60)

    # 创建第五个图
    fig5, ax5 = plt.subplots(figsize=(10, 10))
    visualizer = PathVisualizer()
    obstacles, key_points = visualizer.create_obstacle_map(
        ax5, title="O→A 最短时间路径规划结果"
    )

    start_time = time.time()

    # 重用或重新计算O->A路径
    if O_to_A_result and O_to_A_result['safe']:
        time_path = O_to_A_result['path']
        path_length = O_to_A_result['length']
        is_safe = O_to_A_result['safe']
        print("重用已计算的O->A路径作为最短时间路径")
    else:
        # 重新计算
        planner = RRTStarPlanner(key_points['O'], key_points['A'], obstacles,
                                 max_nodes=2000, step_size=20, goal_bias=0.2)
        time_path = planner.plan()

        if time_path:
            path_length = planner.calculate_path_length(time_path)
            is_safe = planner.is_path_safe(time_path)
        else:
            path_length = float('inf')
            is_safe = False
            time_path = [key_points['O'], key_points['A']]

    robot_speed = 10
    travel_time = path_length / robot_speed
    elapsed_time = time.time() - start_time

    print(f"路径长度: {path_length:.2f}")
    print(f"旅行时间: {travel_time:.2f}秒 (速度: {robot_speed}单位/秒)")
    print(f"计算时间: {elapsed_time:.2f}秒")
    print(f"安全性: {'安全' if is_safe else '有风险'}")

    # 绘制路径
    visualizer.plot_path(ax5, time_path, {
        'name': 'O→A最短时间',
        'length': path_length,
        'travel_time': travel_time,
        'time': elapsed_time,
        'safe': is_safe
    }, obstacles, key_points)

    plt.tight_layout()
    plt.show()

    return {
        'path': time_path,
        'distance': path_length,
        'travel_time': travel_time,
        'compute_time': elapsed_time,
        'safe': is_safe
    }


def print_summary(results):
    """打印结果汇总"""
    print(f"\n{'=' * 70}")
    print("计算结果汇总")
    print('=' * 70)

    for path_name, data in results.items():
        if data:
            print(f"\n{path_name}:")
            if 'travel_time' in data:
                print(f"  距离: {data['distance']:.2f}")
                print(f"  旅行时间: {data['travel_time']:.2f}秒")
                print(f"  计算时间: {data['compute_time']:.2f}秒")
            elif 'length' in data:
                print(f"  距离: {data['length']:.2f}")
                print(f"  计算时间: {data['time']:.2f}秒")

            print(f"  安全性: {'安全' if data['safe'] else '有碰撞风险'}")

            if 'order' in data and data['order']:
                order_str = 'O->' + '->'.join(['ABC'[i - 1] for i in data['order']]) + '->O'
                print(f"  访问顺序: {order_str}")

            print(f"  路径点数: {len(data['path']) if data['path'] else 0}")
            print("-" * 60)


def main():
    """主函数：依次计算并显示所有路径"""
    results = {}

    # 1. 计算O->A路径
    print("\n" + "=" * 80)
    print("第1步：计算 O→A 路径")
    print("=" * 80)
    results['O->A'] = calculate_path_O_to_A()

    # 2. 计算O->B路径
    print("\n" + "=" * 80)
    print("第2步：计算 O→B 路径")
    print("=" * 80)
    results['O->B'] = calculate_path_O_to_B()

    # 3. 计算O->C路径
    print("\n" + "=" * 80)
    print("第3步：计算 O→C 路径")
    print("=" * 80)
    results['O->C'] = calculate_path_O_to_C()

    # 4. 计算O->A->B->C->O路径
    print("\n" + "=" * 80)
    print("第4步：计算 O→A→B→C→O TSP路径")
    print("=" * 80)
    results['O->A->B->C->O'] = calculate_path_O_to_A_to_B_to_C_to_O()

    # 5. 计算O->A最短时间路径
    print("\n" + "=" * 80)
    print("第5步：计算 O→A 最短时间路径")
    print("=" * 80)
    results['O->A (最短时间)'] = calculate_O_to_A_shortest_time(results.get('O->A'))

    # 打印汇总结果
    print_summary(results)

    return results


# 运行主程序
if __name__ == "__main__":
    results = main()