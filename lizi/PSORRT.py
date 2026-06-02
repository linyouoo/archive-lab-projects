import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from matplotlib.lines import Line2D
import random
import math
import time

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False


class ObstacleManager:
    """障碍物管理器"""

    def __init__(self, obstacles):
        self.obstacles = obstacles

    def point_in_rectangle(self, point, vertices):
        """检查点是否在矩形内"""
        px, py = point
        min_x = min(v[0] for v in vertices)
        max_x = max(v[0] for v in vertices)
        min_y = min(v[1] for v in vertices)
        max_y = max(v[1] for v in vertices)
        return min_x <= px <= max_x and min_y <= py <= max_y

    def point_in_circle(self, point, center, radius):
        """检查点是否在圆内"""
        px, py = point
        cx, cy = center
        distance = math.sqrt((px - cx) ** 2 + (py - cy) ** 2)
        return distance <= radius

    def point_in_polygon(self, point, vertices):
        """使用射线法判断点是否在多边形内"""
        px, py = point
        n = len(vertices)
        inside = False

        p1x, p1y = vertices[0]
        for i in range(1, n + 1):
            p2x, p2y = vertices[i % n]
            if py > min(p1y, p2y):
                if py <= max(p1y, p2y):
                    if px <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (py - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or px <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y

        return inside

    def is_collision(self, point):
        """检查点是否与障碍物碰撞"""
        for obs in self.obstacles:
            if obs['type'] == 'rectangle':
                if self.point_in_rectangle(point, obs['vertices']):
                    return True
            elif obs['type'] == 'circle':
                if self.point_in_circle(point, obs['center'], obs['radius']):
                    return True
            elif obs['type'] == 'polygon':
                if self.point_in_polygon(point, obs['vertices']):
                    return True
        return False

    def line_collision(self, point1, point2, step_size=5):
        """检查线段是否与障碍物碰撞"""
        x1, y1 = point1
        x2, y2 = point2

        # 计算线段长度
        dx = x2 - x1
        dy = y2 - y1
        length = math.sqrt(dx ** 2 + dy ** 2)

        if length == 0:
            return False

        # 沿线段采样检查
        num_steps = int(length / step_size) + 1
        for i in range(num_steps + 1):
            t = i / num_steps
            x = x1 + t * dx
            y = y1 + t * dy
            if self.is_collision((x, y)):
                return True

        return False

    def distance_to_obstacles(self, point):
        """计算点到最近障碍物的距离"""
        min_distance = float('inf')

        for obs in self.obstacles:
            if obs['type'] == 'circle':
                cx, cy = obs['center']
                radius = obs['radius']
                px, py = point
                distance = math.sqrt((px - cx) ** 2 + (py - cy) ** 2) - radius
                min_distance = min(min_distance, distance)
            elif obs['type'] == 'rectangle' or obs['type'] == 'polygon':
                # 对于多边形，计算到每条边的最短距离
                vertices = obs['vertices']
                for i in range(len(vertices)):
                    p1 = vertices[i]
                    p2 = vertices[(i + 1) % len(vertices)]

                    # 计算点到线段的最短距离
                    px, py = point
                    x1, y1 = p1
                    x2, y2 = p2

                    # 线段向量
                    line_vec = (x2 - x1, y2 - y1)
                    point_vec = (px - x1, py - y1)

                    line_len = line_vec[0] ** 2 + line_vec[1] ** 2
                    if line_len == 0:
                        distance = math.sqrt(point_vec[0] ** 2 + point_vec[1] ** 2)
                    else:
                        # 计算投影
                        t = max(0, min(1, (point_vec[0] * line_vec[0] + point_vec[1] * line_vec[1]) / line_len))
                        projection = (x1 + t * line_vec[0], y1 + t * line_vec[1])
                        distance = math.sqrt((px - projection[0]) ** 2 + (py - projection[1]) ** 2)

                    min_distance = min(min_distance, distance)

        return min_distance


class RRTPlanner:
    """RRT路径规划器"""

    def __init__(self, start, goal, obstacle_manager, bounds, max_iter=2000, step_size=30):
        self.start = start
        self.goal = goal
        self.obstacle_manager = obstacle_manager
        self.bounds = bounds
        self.max_iter = max_iter
        self.step_size = step_size

        # 树结构
        self.nodes = [start]
        self.parents = {0: -1}  # 节点索引 -> 父节点索引
        self.costs = {0: 0}  # 节点索引 -> 累积成本

    def random_point(self):
        """生成随机点"""
        if random.random() < 0.1:  # 10%的概率直接选择目标点
            return self.goal

        return (random.uniform(self.bounds[0][0], self.bounds[0][1]),
                random.uniform(self.bounds[1][0], self.bounds[1][1]))

    def nearest_node(self, point):
        """找到最近的节点"""
        min_dist = float('inf')
        nearest_idx = 0

        for i, node in enumerate(self.nodes):
            dist = math.sqrt((node[0] - point[0]) ** 2 + (node[1] - point[1]) ** 2)
            if dist < min_dist:
                min_dist = dist
                nearest_idx = i

        return nearest_idx

    def steer(self, from_point, to_point):
        """从from_point向to_point方向扩展"""
        dx = to_point[0] - from_point[0]
        dy = to_point[1] - from_point[1]
        dist = math.sqrt(dx ** 2 + dy ** 2)

        if dist == 0:
            return from_point

        # 限制步长
        if dist > self.step_size:
            dx = dx * self.step_size / dist
            dy = dy * self.step_size / dist

        new_point = (from_point[0] + dx, from_point[1] + dy)

        # 确保在边界内
        new_point = (max(self.bounds[0][0], min(self.bounds[0][1], new_point[0])),
                     max(self.bounds[1][0], min(self.bounds[1][1], new_point[1])))

        return new_point

    def plan(self):
        """执行RRT规划"""
        for iteration in range(self.max_iter):
            # 生成随机点
            rand_point = self.random_point()

            # 找到最近节点
            nearest_idx = self.nearest_node(rand_point)
            nearest_point = self.nodes[nearest_idx]

            # 向随机点方向扩展
            new_point = self.steer(nearest_point, rand_point)

            # 检查路径是否碰撞
            if not self.obstacle_manager.line_collision(nearest_point, new_point):
                # 添加新节点
                self.nodes.append(new_point)
                new_idx = len(self.nodes) - 1
                self.parents[new_idx] = nearest_idx
                self.costs[new_idx] = self.costs[nearest_idx] + \
                                      math.sqrt((new_point[0] - nearest_point[0]) ** 2 +
                                                (new_point[1] - nearest_point[1]) ** 2)

                # 检查是否到达目标附近
                if math.sqrt((new_point[0] - self.goal[0]) ** 2 +
                             (new_point[1] - self.goal[1]) ** 2) < self.step_size:
                    # 尝试直接连接到目标
                    if not self.obstacle_manager.line_collision(new_point, self.goal):
                        self.nodes.append(self.goal)
                        goal_idx = len(self.nodes) - 1
                        self.parents[goal_idx] = new_idx
                        self.costs[goal_idx] = self.costs[new_idx] + \
                                               math.sqrt((self.goal[0] - new_point[0]) ** 2 +
                                                         (self.goal[1] - new_point[1]) ** 2)

                        # 回溯路径
                        return self.extract_path(goal_idx)

        # 如果未找到路径，返回空列表
        return []

    def extract_path(self, goal_idx):
        """从目标节点回溯路径"""
        path = []
        current_idx = goal_idx

        while current_idx != -1:
            path.append(self.nodes[current_idx])
            current_idx = self.parents.get(current_idx, -1)

        path.reverse()
        return path

    def get_tree(self):
        """获取树结构用于可视化"""
        edges = []
        for child_idx, parent_idx in self.parents.items():
            if parent_idx != -1:
                edges.append((self.nodes[parent_idx], self.nodes[child_idx]))
        return edges


class HybridPSORRTPlanner:
    """PSO和RRT混合路径规划器"""

    def __init__(self, start_point, end_point, obstacles,
                 num_particles=40, max_iter=80, rrt_iter=1000):
        self.start_point = start_point
        self.end_point = end_point
        self.obstacle_manager = ObstacleManager(obstacles)
        self.num_particles = num_particles
        self.max_iter = max_iter
        self.rrt_iter = rrt_iter
        self.bounds = [(0, 800), (0, 800)]

        # RRT初始化
        self.rrt = RRTPlanner(start_point, end_point, self.obstacle_manager,
                              self.bounds, max_iter=rrt_iter)

    def path_length(self, path):
        """计算路径长度"""
        total_length = 0
        for i in range(len(path) - 1):
            dx = path[i + 1][0] - path[i][0]
            dy = path[i + 1][1] - path[i][1]
            total_length += math.sqrt(dx ** 2 + dy ** 2)
        return total_length

    def smoothness_penalty(self, path):
        """计算路径平滑度惩罚"""
        if len(path) < 3:
            return 0

        penalty = 0
        for i in range(1, len(path) - 1):
            v1 = (path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
            v2 = (path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])

            dot_product = v1[0] * v2[0] + v1[1] * v2[1]
            mag_v1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2)
            mag_v2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2)

            if mag_v1 == 0 or mag_v2 == 0:
                continue

            cos_angle = dot_product / (mag_v1 * mag_v2)
            cos_angle = max(-1, min(1, cos_angle))
            angle = math.acos(cos_angle)
            penalty += angle

        return penalty

    def collision_penalty(self, path):
        """计算碰撞惩罚"""
        penalty = 0
        for i in range(len(path) - 1):
            if self.obstacle_manager.line_collision(path[i], path[i + 1]):
                penalty += 100

        # 额外检查路径点本身
        for point in path:
            if self.obstacle_manager.is_collision(point):
                penalty += 50

        return penalty

    def safety_reward(self, path):
        """安全奖励 - 鼓励路径远离障碍物"""
        reward = 0
        for point in path:
            distance = self.obstacle_manager.distance_to_obstacles(point)
            if distance > 20:  # 距离障碍物20个单位以上有奖励
                reward += min(distance, 50)  # 最多奖励50

        return -reward  # 转换为负值（因为适应度是越小越好）

    def fitness_function(self, particle):
        """适应度函数"""
        path = [self.start_point]

        # 将粒子转换为路径点
        num_intermediate_points = len(particle) // 2
        for i in range(num_intermediate_points):
            x = particle[i * 2]
            y = particle[i * 2 + 1]
            path.append((x, y))

        path.append(self.end_point)

        # 计算各项成本
        length_cost = self.path_length(path)
        collision_cost = self.collision_penalty(path)
        smoothness_cost = self.smoothness_penalty(path)
        safety_cost = self.safety_reward(path)

        # 总适应度值（越小越好）
        fitness = (length_cost * 1.0 +
                   collision_cost * 10.0 +
                   smoothness_cost * 5.0 +
                   safety_cost * 0.5)

        return fitness, path

    def rrt_guided_initialization(self, num_waypoints=5):
        """使用RRT路径引导PSO初始化"""
        # 运行RRT获取初始路径
        rrt_path = self.rrt.plan()

        if not rrt_path:
            return None

        # 从RRT路径中采样关键点作为PSO初始粒子
        num_samples = min(num_waypoints, len(rrt_path) - 2)
        if num_samples <= 0:
            return None

        # 在RRT路径上均匀采样
        indices = np.linspace(1, len(rrt_path) - 2, num_samples, dtype=int)
        key_points = [rrt_path[i] for i in indices]

        # 转换为粒子
        particle = []
        for point in key_points:
            particle.extend(point)

        return particle

    def optimize(self, intermediate_points=5, use_rrt_guide=True):
        """执行混合优化"""
        particles = []
        velocities = []

        # 初始化粒子群
        for i in range(self.num_particles):
            if use_rrt_guide and i == 0 and intermediate_points <= 10:
                # 第一个粒子使用RRT引导的初始化
                rrt_guided = self.rrt_guided_initialization(intermediate_points)
                if rrt_guided:
                    particle = rrt_guided
                else:
                    particle = self.random_particle(intermediate_points)
            else:
                particle = self.random_particle(intermediate_points)

            particles.append(particle[:])
            velocities.append([random.uniform(-10, 10) for _ in range(len(particle))])

        # PSO优化
        return self.pso_optimize(particles, velocities, intermediate_points)

    def random_particle(self, intermediate_points):
        """生成随机粒子"""
        particle = []
        for _ in range(intermediate_points):
            x = random.uniform(self.bounds[0][0], self.bounds[0][1])
            y = random.uniform(self.bounds[1][0], self.bounds[1][1])
            particle.extend([x, y])
        return particle

    def pso_optimize(self, particles, velocities, intermediate_points):
        """执行PSO优化"""
        personal_best_positions = [p[:] for p in particles]
        personal_best_fitness = [float('inf')] * self.num_particles

        # 计算初始适应度
        for i, particle in enumerate(particles):
            fitness, _ = self.fitness_function(particle)
            if fitness < personal_best_fitness[i]:
                personal_best_fitness[i] = fitness
                personal_best_positions[i] = particle[:]

        # 找到全局最优
        global_best_idx = min(range(self.num_particles),
                              key=lambda i: personal_best_fitness[i])
        global_best_position = personal_best_positions[global_best_idx][:]
        global_best_fitness = personal_best_fitness[global_best_idx]

        # PSO参数
        w_max = 0.9
        w_min = 0.4
        c1 = 2.0
        c2 = 2.0

        convergence_history = []

        for iteration in range(self.max_iter):
            # 动态调整惯性权重
            w = w_max - (w_max - w_min) * iteration / self.max_iter

            for i in range(self.num_particles):
                # 更新速度
                for j in range(len(particles[i])):
                    r1 = random.random()
                    r2 = random.random()

                    velocities[i][j] = (w * velocities[i][j] +
                                        c1 * r1 * (personal_best_positions[i][j] - particles[i][j]) +
                                        c2 * r2 * (global_best_position[j] - particles[i][j]))

                    # 限制速度
                    velocities[i][j] = max(-50, min(50, velocities[i][j]))

                # 更新位置
                for j in range(len(particles[i])):
                    particles[i][j] += velocities[i][j]

                    # 限制边界
                    dim = j % 2
                    particles[i][j] = max(self.bounds[dim][0],
                                          min(self.bounds[dim][1], particles[i][j]))

                # 评估新位置
                fitness, _ = self.fitness_function(particles[i])
                if fitness < personal_best_fitness[i]:
                    personal_best_fitness[i] = fitness
                    personal_best_positions[i] = particles[i][:]

            # 更新全局最优
            current_global_best_idx = min(range(self.num_particles),
                                          key=lambda i: personal_best_fitness[i])
            if personal_best_fitness[current_global_best_idx] < global_best_fitness:
                global_best_idx = current_global_best_idx
                global_best_position = personal_best_positions[global_best_idx][:]
                global_best_fitness = personal_best_fitness[global_best_idx]

            convergence_history.append(global_best_fitness)

            # 早停条件
            if iteration > 20 and abs(convergence_history[-1] - convergence_history[-20]) < 1e-6:
                break

        # 返回最优路径
        _, best_path = self.fitness_function(global_best_position)
        return best_path, global_best_fitness


def create_obstacle_map(ax=None, show_points=True, show_labels=True):
    """创建障碍物地图"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 12))
    else:
        fig = ax.figure

    ax.set_xlim(0, 800)
    ax.set_ylim(0, 800)
    ax.set_aspect('equal')
    ax.set_xlabel('X坐标', fontsize=12)
    ax.set_ylabel('Y坐标', fontsize=12)
    ax.set_title('机器人避障问题 - PSO+RRT混合路径规划', fontsize=14, fontweight='bold', pad=20)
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


def solve_problem_with_hybrid():
    """使用PSO+RRT混合算法解决问题"""
    fig, ax, obstacles, key_points = create_obstacle_map()

    results = {}
    all_paths = []

    paths_to_calculate = [
        ('O->A', key_points['O'], key_points['A']),
        ('O->B', key_points['O'], key_points['B']),
        ('O->C', key_points['O'], key_points['C'])
    ]

    # 为每条路径单独绘制
    colors = ['blue', 'green', 'orange']

    for idx, (name, start, end) in enumerate(paths_to_calculate):
        print(f"正在计算{name}路径 (PSO+RRT混合算法)...")

        # 创建混合规划器
        hybrid_planner = HybridPSORRTPlanner(start, end, obstacles,
                                             num_particles=40, max_iter=80)

        # 运行RRT并获取树结构（用于可视化）
        rrt_edges = hybrid_planner.rrt.get_tree()

        # 运行混合优化
        start_time = time.time()
        path, fitness = hybrid_planner.optimize(intermediate_points=6, use_rrt_guide=True)
        computation_time = time.time() - start_time

        if path:
            path_length = hybrid_planner.path_length(path)
            results[name] = {'path': path, 'length': path_length,
                             'fitness': fitness, 'time': computation_time}

            # 绘制RRT树（稀疏绘制）
            if idx == 0:  # 只绘制第一个路径的RRT树，避免过于杂乱
                for edge in rrt_edges[::20]:  # 每20条边绘制一条
                    ax.plot([edge[0][0], edge[1][0]], [edge[0][1], edge[1][1]],
                            color='gray', alpha=0.3, linewidth=0.5)

            # 绘制优化后的路径
            path_x = [point[0] for point in path]
            path_y = [point[1] for point in path]
            ax.plot(path_x, path_y, linewidth=3, label=f'{name}, 距离: {path_length:.2f}',
                    color=colors[idx], alpha=0.8)

            # 绘制路径点
            ax.scatter(path_x[1:-1], path_y[1:-1], color=colors[idx], s=50, zorder=5)

            all_paths.append(path)

            print(f"  {name}: 距离={path_length:.2f}, 计算时间={computation_time:.2f}秒")
        else:
            print(f"  {name}: 未找到有效路径")

    # 计算O->A->B->C->O的TSP路径
    print("\n正在计算O->A->B->C->O路径...")
    tsp_points = [key_points['O'], key_points['A'], key_points['B'], key_points['C']]

    # 使用混合算法计算TSP
    import itertools
    min_distance = float('inf')
    best_tsp_path = []

    for perm in itertools.permutations([1, 2, 3]):
        current_perm = [tsp_points[0]] + [tsp_points[i] for i in perm]

        total_distance = 0
        full_path = []

        for i in range(len(current_perm) - 1):
            planner = HybridPSORRTPlanner(current_perm[i], current_perm[i + 1], obstacles)
            segment_path, _ = planner.optimize(intermediate_points=4, use_rrt_guide=True)
            total_distance += planner.path_length(segment_path)

            if i == 0:
                full_path = segment_path
            else:
                full_path.extend(segment_path[1:])

        # 回到起点
        planner = HybridPSORRTPlanner(current_perm[-1], tsp_points[0], obstacles)
        segment_path, _ = planner.optimize(intermediate_points=4, use_rrt_guide=True)
        total_distance += planner.path_length(segment_path)
        full_path.extend(segment_path[1:])

        if total_distance < min_distance:
            min_distance = total_distance
            best_tsp_path = full_path

    if best_tsp_path:
        results['O->A->B->C->O'] = {'path': best_tsp_path, 'length': min_distance}

        # 绘制TSP路径
        path_x = [point[0] for point in best_tsp_path]
        path_y = [point[1] for point in best_tsp_path]
        ax.plot(path_x, path_y, linewidth=3, linestyle='--',
                label=f'O->A->B->C->O, 距离: {min_distance:.2f}', color='purple', alpha=0.8)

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
                      label='障碍物区域'),
        Line2D([0], [0], color='gray', alpha=0.3, linewidth=0.5,
               label='RRT搜索树（部分）')
    ]

    ax.legend(handles=legend_elements + ax.get_lines()[-4:],
              loc='upper right', fontsize=9, ncol=2)

    # 添加边框
    border = patches.Rectangle((0, 0), 800, 800, linewidth=2,
                               edgecolor='black', facecolor='none', linestyle='-')
    ax.add_patch(border)

    # 显示算法信息
    info_text = "算法: PSO+RRT混合路径规划\n"
    info_text += f"粒子数: 40, 迭代次数: 80\n"
    info_text += f"RRT迭代: 1000, 中间点: 6\n"
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    plt.show()

    # 打印结果
    print("\n=== 混合算法计算结果 ===")
    for path_name, data in results.items():
        if 'time' in data:
            print(f"{path_name}: 距离={data['length']:.2f}, 适应度={data['fitness']:.2f}, "
                  f"计算时间={data['time']:.2f}秒")
        else:
            print(f"{path_name}: 距离={data['length']:.2f}")

    return results


# 运行求解
if __name__ == "__main__":
    print("=" * 60)
    print("机器人避障路径规划 - PSO+RRT混合算法")
    print("=" * 60)

    # 运行混合算法
    results = solve_problem_with_hybrid()