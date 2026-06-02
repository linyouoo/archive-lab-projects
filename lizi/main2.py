import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from matplotlib.lines import Line2D
import random
import math
import time
import itertools

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False


class ObstacleManager:
    """障碍物管理器"""

    def __init__(self, obstacles, safety_distance=10):
        self.obstacles = obstacles
        self.safety_distance = safety_distance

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

    def point_safety_distance_violation(self, point):
        """检查点是否违反安全距离约束"""
        for obs in self.obstacles:
            if obs['type'] == 'circle':
                cx, cy = obs['center']
                radius = obs['radius']
                px, py = point
                distance = math.sqrt((px - cx) ** 2 + (py - cy) ** 2)
                if distance <= radius + self.safety_distance:
                    return True
            elif obs['type'] == 'rectangle':
                vertices = obs['vertices']
                # 检查点是否在扩大后的矩形内
                min_x = min(v[0] for v in vertices) - self.safety_distance
                max_x = max(v[0] for v in vertices) + self.safety_distance
                min_y = min(v[1] for v in vertices) - self.safety_distance
                max_y = max(v[1] for v in vertices) + self.safety_distance

                px, py = point
                # 检查点是否在扩大后的矩形内
                if min_x <= px <= max_x and min_y <= py <= max_y:
                    # 检查到每条边的最小距离
                    for i in range(len(vertices)):
                        p1 = vertices[i]
                        p2 = vertices[(i + 1) % len(vertices)]

                        # 计算点到线段的最短距离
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

                        if distance <= self.safety_distance:
                            return True
            elif obs['type'] == 'polygon':
                vertices = obs['vertices']
                # 检查点是否在扩大后的多边形内
                # 首先检查原始多边形内部
                if self.point_in_polygon(point, vertices):
                    return True

                # 检查到每条边的距离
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

                    if distance <= self.safety_distance:
                        return True

        return False

    def line_safety_distance_violation(self, point1, point2, step_size=2):
        """检查线段是否违反安全距离约束"""
        x1, y1 = point1
        x2, y2 = point2

        # 计算线段长度
        dx = x2 - x1
        dy = y2 - y1
        length = math.sqrt(dx ** 2 + dy ** 2)

        if length == 0:
            return self.point_safety_distance_violation(point1)

        # 沿线段密集采样检查（因为安全距离要求更严格）
        num_steps = int(length / step_size) + 1
        for i in range(num_steps + 1):
            t = i / num_steps
            x = x1 + t * dx
            y = y1 + t * dy
            if self.point_safety_distance_violation((x, y)):
                return True

        return False

    def is_collision(self, point):
        """检查点是否与障碍物碰撞（原始障碍物，不考虑安全距离）"""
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

    def distance_to_obstacles(self, point):
        """计算点到最近障碍物的距离（考虑安全距离）"""
        min_distance = float('inf')

        for obs in self.obstacles:
            if obs['type'] == 'circle':
                cx, cy = obs['center']
                radius = obs['radius']
                px, py = point
                distance = math.sqrt((px - cx) ** 2 + (py - cy) ** 2) - radius
                min_distance = min(min_distance, distance)
            elif obs['type'] == 'rectangle' or obs['type'] == 'polygon':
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

    def create_safety_boundaries(self, ax):
        """创建安全边界可视化"""
        for obs in self.obstacles:
            if obs['type'] == 'circle':
                cx, cy = obs['center']
                radius = obs['radius']
                safety_circle = patches.Circle((cx, cy), radius + self.safety_distance,
                                               linewidth=1.5, edgecolor='red',
                                               facecolor='none', alpha=0.5, linestyle='--')
                ax.add_patch(safety_circle)
            elif obs['type'] == 'rectangle':
                vertices = obs['vertices']
                min_x = min(v[0] for v in vertices) - self.safety_distance
                max_x = max(v[0] for v in vertices) + self.safety_distance
                min_y = min(v[1] for v in vertices) - self.safety_distance
                max_y = max(v[1] for v in vertices) + self.safety_distance

                safety_rect = patches.Rectangle((min_x, min_y),
                                                max_x - min_x, max_y - min_y,
                                                linewidth=1.5, edgecolor='red',
                                                facecolor='none', alpha=0.5, linestyle='--')
                ax.add_patch(safety_rect)
            elif obs['type'] == 'polygon':
                vertices = obs['vertices']
                # 创建偏移多边形（简化为扩大边界框）
                min_x = min(v[0] for v in vertices) - self.safety_distance
                max_x = max(v[0] for v in vertices) + self.safety_distance
                min_y = min(v[1] for v in vertices) - self.safety_distance
                max_y = max(v[1] for v in vertices) + self.safety_distance

                safety_poly_vertices = [
                    (min_x, min_y), (max_x, min_y),
                    (max_x, max_y), (min_x, max_y)
                ]

                safety_poly = patches.Polygon(safety_poly_vertices, closed=True,
                                              linewidth=1.5, edgecolor='red',
                                              facecolor='none', alpha=0.5, linestyle='--')
                ax.add_patch(safety_poly)


class RRTPlanner:
    """RRT路径规划器（考虑安全距离）"""

    def __init__(self, start, goal, obstacle_manager, bounds, max_iter=3000, step_size=30):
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

        # 检查起点和终点是否安全
        if self.obstacle_manager.point_safety_distance_violation(start):
            print(f"警告：起点{start}违反安全距离约束！")
        if self.obstacle_manager.point_safety_distance_violation(goal):
            print(f"警告：终点{goal}违反安全距离约束！")

    def random_point(self):
        """生成随机点"""
        if random.random() < 0.15:  # 15%的概率直接选择目标点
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
        """执行RRT规划（考虑安全距离）"""
        for iteration in range(self.max_iter):
            # 生成随机点
            rand_point = self.random_point()

            # 找到最近节点
            nearest_idx = self.nearest_node(rand_point)
            nearest_point = self.nodes[nearest_idx]

            # 向随机点方向扩展
            new_point = self.steer(nearest_point, rand_point)

            # 检查路径是否违反安全距离约束
            if not self.obstacle_manager.line_safety_distance_violation(nearest_point, new_point):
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
                    if not self.obstacle_manager.line_safety_distance_violation(new_point, self.goal):
                        self.nodes.append(self.goal)
                        goal_idx = len(self.nodes) - 1
                        self.parents[goal_idx] = new_idx
                        self.costs[goal_idx] = self.costs[new_idx] + \
                                               math.sqrt((self.goal[0] - new_point[0]) ** 2 +
                                                         (self.goal[1] - new_point[1]) ** 2)

                        # 回溯路径
                        return self.extract_path(goal_idx)

        # 如果未找到路径，尝试使用放宽条件（仅避免直接碰撞）
        print("RRT未找到满足安全距离的路径，尝试使用放宽条件...")
        return self.plan_relaxed()

    def plan_relaxed(self):
        """放宽条件的RRT规划（仅避免直接碰撞）"""
        for iteration in range(self.max_iter // 2):
            # 生成随机点
            rand_point = self.random_point()

            # 找到最近节点
            nearest_idx = self.nearest_node(rand_point)
            nearest_point = self.nodes[nearest_idx]

            # 向随机点方向扩展
            new_point = self.steer(nearest_point, rand_point)

            # 检查路径是否碰撞（不考虑安全距离）
            safe = True
            # 采样检查路径
            x1, y1 = nearest_point
            x2, y2 = new_point
            dx = x2 - x1
            dy = y2 - y1
            length = math.sqrt(dx ** 2 + dy ** 2)

            if length > 0:
                num_steps = int(length / 5) + 1
                for i in range(num_steps + 1):
                    t = i / num_steps
                    x = x1 + t * dx
                    y = y1 + t * dy
                    if self.obstacle_manager.is_collision((x, y)):
                        safe = False
                        break

            if safe:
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
                    safe_to_goal = True
                    x1, y1 = new_point
                    x2, y2 = self.goal
                    dx = x2 - x1
                    dy = y2 - y1
                    length = math.sqrt(dx ** 2 + dy ** 2)

                    if length > 0:
                        num_steps = int(length / 5) + 1
                        for i in range(num_steps + 1):
                            t = i / num_steps
                            x = x1 + t * dx
                            y = y1 + t * dy
                            if self.obstacle_manager.is_collision((x, y)):
                                safe_to_goal = False
                                break

                    if safe_to_goal:
                        self.nodes.append(self.goal)
                        goal_idx = len(self.nodes) - 1
                        self.parents[goal_idx] = new_idx
                        self.costs[goal_idx] = self.costs[new_idx] + \
                                               math.sqrt((self.goal[0] - new_point[0]) ** 2 +
                                                         (self.goal[1] - new_point[1]) ** 2)

                        # 回溯路径
                        return self.extract_path(goal_idx)

        # 如果未找到路径，返回空列表
        print("警告：未找到任何可行路径！")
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
    """PSO和RRT混合路径规划器（考虑安全距离）"""

    def __init__(self, start_point, end_point, obstacles,
                 num_particles=40, max_iter=100, rrt_iter=3000, safety_distance=10):
        self.start_point = start_point
        self.end_point = end_point
        self.safety_distance = safety_distance
        self.obstacle_manager = ObstacleManager(obstacles, safety_distance)
        self.num_particles = num_particles
        self.max_iter = max_iter
        self.rrt_iter = rrt_iter
        self.bounds = [(0, 800), (0, 800)]

        # RRT初始化
        self.rrt = RRTPlanner(start_point, end_point, self.obstacle_manager,
                              self.bounds, max_iter=rrt_iter)

        # 检查起点和终点是否安全
        self.check_start_end_safety()

    def check_start_end_safety(self):
        """检查起点和终点是否安全"""
        if self.obstacle_manager.point_safety_distance_violation(self.start_point):
            print(f"严重警告：起点{self.start_point}违反安全距离约束！")
            print("路径规划可能失败或机器人将发生碰撞！")

        if self.obstacle_manager.point_safety_distance_violation(self.end_point):
            print(f"严重警告：终点{self.end_point}违反安全距离约束！")
            print("路径规划可能失败或机器人将发生碰撞！")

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

    def safety_distance_violation_penalty(self, path):
        """计算安全距离违反惩罚（高惩罚值）"""
        penalty = 0

        # 检查每个路径段
        for i in range(len(path) - 1):
            if self.obstacle_manager.line_safety_distance_violation(path[i], path[i + 1], step_size=1):
                # 计算违反的程度
                segment_length = math.sqrt((path[i + 1][0] - path[i][0]) ** 2 +
                                           (path[i + 1][1] - path[i][1]) ** 2)
                penalty += 1000 * segment_length  # 高惩罚

        # 检查路径点本身
        for point in path:
            if self.obstacle_manager.point_safety_distance_violation(point):
                penalty += 5000  # 非常高惩罚

        return penalty

    def safety_margin_reward(self, path):
        """安全裕度奖励 - 鼓励路径远离障碍物（超过安全距离）"""
        reward = 0
        min_safety_margin = float('inf')

        for i in range(len(path) - 1):
            # 在路径段上采样检查
            x1, y1 = path[i]
            x2, y2 = path[i + 1]
            dx = x2 - x1
            dy = y2 - y1
            length = math.sqrt(dx ** 2 + dy ** 2)

            if length > 0:
                # 采样检查
                num_samples = max(2, int(length / 10))
                for j in range(num_samples + 1):
                    t = j / num_samples
                    x = x1 + t * dx
                    y = y1 + t * dy

                    # 计算到最近障碍物的距离
                    distance = self.obstacle_manager.distance_to_obstacles((x, y))

                    # 记录最小安全裕度
                    min_safety_margin = min(min_safety_margin, distance)

                    # 如果超过安全距离，给予奖励
                    if distance > self.safety_distance:
                        extra_margin = distance - self.safety_distance
                        reward += extra_margin * 0.1  # 小奖励鼓励保持裕度
                    else:
                        # 如果低于安全距离，给予惩罚（但安全距离违反已经在另一个函数中处理）
                        pass

        # 额外奖励：如果最小安全裕度较大
        if min_safety_margin > self.safety_distance + 5:
            reward += 20

        return -reward  # 转换为负值（因为适应度是越小越好）

    def collision_penalty(self, path):
        """计算直接碰撞惩罚（原始障碍物）"""
        penalty = 0
        for i in range(len(path) - 1):
            x1, y1 = path[i]
            x2, y2 = path[i + 1]
            dx = x2 - x1
            dy = y2 - y1
            length = math.sqrt(dx ** 2 + dy ** 2)

            if length > 0:
                # 采样检查
                num_steps = int(length / 5) + 1
                for j in range(num_steps + 1):
                    t = j / num_steps
                    x = x1 + t * dx
                    y = y1 + t * dy
                    if self.obstacle_manager.is_collision((x, y)):
                        penalty += 10000  # 直接碰撞给予极高惩罚
                        break

        return penalty

    def fitness_function(self, particle):
        """适应度函数（考虑安全距离）"""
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
        safety_violation_cost = self.safety_distance_violation_penalty(path)
        collision_cost = self.collision_penalty(path)  # 直接碰撞成本
        smoothness_cost = self.smoothness_penalty(path)
        safety_margin_cost = self.safety_margin_reward(path)

        # 总适应度值（越小越好）
        # 安全距离违反和直接碰撞给予极高权重
        fitness = (length_cost * 1.0 +
                   safety_violation_cost * 100.0 +  # 高权重
                   collision_cost * 1000.0 +  # 极高权重
                   smoothness_cost * 5.0 +
                   safety_margin_cost * 0.5)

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
            # 在安全区域内生成点（避免明显不安全的区域）
            attempts = 0
            while attempts < 10:
                x = random.uniform(self.bounds[0][0], self.bounds[0][1])
                y = random.uniform(self.bounds[1][0], self.bounds[1][1])

                # 检查点是否在安全距离内（轻微惩罚，但不是完全禁止）
                if not self.obstacle_manager.point_safety_distance_violation((x, y)):
                    particle.extend([x, y])
                    break
                attempts += 1

            if attempts >= 10:
                # 如果找不到安全点，使用随机点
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

        # 检查最终路径是否安全
        if self.check_path_safety(best_path):
            print("路径满足安全距离约束")
        else:
            print("警告：路径可能存在安全距离违反！")

        return best_path, global_best_fitness

    def check_path_safety(self, path):
        """检查路径是否完全安全"""
        # 检查每个路径段
        for i in range(len(path) - 1):
            if self.obstacle_manager.line_safety_distance_violation(path[i], path[i + 1], step_size=1):
                return False

        # 检查路径点本身
        for point in path:
            if self.obstacle_manager.point_safety_distance_violation(point):
                return False

        return True


def create_obstacle_map(ax=None, show_points=True, show_labels=True, show_safety_boundaries=True):
    """创建障碍物地图（包含安全边界）"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 10))
    else:
        fig = ax.figure

    ax.set_xlim(0, 800)
    ax.set_ylim(0, 800)
    ax.set_aspect('equal')
    ax.set_xlabel('X坐标', fontsize=12)
    ax.set_ylabel('Y坐标', fontsize=12)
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
                ax.text(x, y, str(obs['id']), fontsize=9, ha='center', va='center',
                        fontweight='bold', bbox=dict(boxstyle='circle,pad=0.2',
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
            ax.plot(x, y, 'o', markersize=8, markeredgecolor='black',
                    markerfacecolor=color, markeredgewidth=1.5)
            ax.text(x + 15, y + 15, f'{label}({x},{y})', fontsize=10,
                    fontweight='bold', color=color,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                              edgecolor=color, alpha=0.8))

    return fig, ax, obstacles, key_points


def draw_path(ax, path, color='blue', linewidth=2.5, alpha=0.8, label=None, show_points=True):
    """绘制路径"""
    if len(path) < 2:
        return []

    # 提取坐标
    x_coords = [p[0] for p in path]
    y_coords = [p[1] for p in path]

    # 绘制路径
    line, = ax.plot(x_coords, y_coords, color=color, linewidth=linewidth,
                    alpha=alpha, zorder=10, label=label)

    # 绘制路径点
    if show_points:
        ax.plot(x_coords, y_coords, 'o', color=color, markersize=4, alpha=0.5, zorder=5)

    return [line]


def solve_problem_with_hybrid():
    """使用PSO+RRT混合算法解决问题（考虑安全距离）"""

    # 创建四个子图
    fig = plt.figure(figsize=(20, 20))

    # 图1: O->A路径
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.set_xlim(0, 800)
    ax1.set_ylim(0, 800)
    ax1.set_aspect('equal')
    ax1.set_xlabel('X坐标', fontsize=10)
    ax1.set_ylabel('Y坐标', fontsize=10)
    ax1.set_title('路径1: O->A (起点->目标点A)', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')

    # 图2: O->B路径
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.set_xlim(0, 800)
    ax2.set_ylim(0, 800)
    ax2.set_aspect('equal')
    ax2.set_xlabel('X坐标', fontsize=10)
    ax2.set_ylabel('Y坐标', fontsize=10)
    ax2.set_title('路径2: O->B (起点->目标点B)', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')

    # 图3: O->C路径
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.set_xlim(0, 800)
    ax3.set_ylim(0, 800)
    ax3.set_aspect('equal')
    ax3.set_xlabel('X坐标', fontsize=10)
    ax3.set_ylabel('Y坐标', fontsize=10)
    ax3.set_title('路径3: O->C (起点->目标点C)', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, linestyle='--')

    # 图4: O->A->B->C->O TSP路径
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.set_xlim(0, 800)
    ax4.set_ylim(0, 800)
    ax4.set_aspect('equal')
    ax4.set_xlabel('X坐标', fontsize=10)
    ax4.set_ylabel('Y坐标', fontsize=10)
    ax4.set_title('路径4: O->A->B->C->O (TSP最优回路)', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, linestyle='--')

    axes = [ax1, ax2, ax3, ax4]

    # 为每个子图创建障碍物地图
    all_obstacles = []
    all_key_points = []

    for ax in axes:
        _, _, obstacles, key_points = create_obstacle_map(ax, show_points=True, show_labels=True,
                                                          show_safety_boundaries=True)
        all_obstacles.append(obstacles)
        all_key_points.append(key_points)

        # 创建障碍物管理器并添加安全边界可视化
        obstacle_manager = ObstacleManager(obstacles, safety_distance=10)
        obstacle_manager.create_safety_boundaries(ax)

    results = {}

    # 计算O->A路径
    print("\n正在计算O->A路径 (PSO+RRT混合算法，安全距离: 10单位)...")
    start, end = all_key_points[0]['O'], all_key_points[0]['A']
    hybrid_planner = HybridPSORRTPlanner(start, end, all_obstacles[0],
                                         num_particles=50, max_iter=100,
                                         safety_distance=10)

    start_time = time.time()
    path_OA, fitness_OA = hybrid_planner.optimize(intermediate_points=7, use_rrt_guide=True)
    computation_time_OA = time.time() - start_time

    if path_OA:
        path_length_OA = hybrid_planner.path_length(path_OA)
        is_safe_OA = hybrid_planner.check_path_safety(path_OA)
        results['O->A'] = {'path': path_OA, 'length': path_length_OA,
                           'fitness': fitness_OA, 'time': computation_time_OA,
                           'safe': is_safe_OA}

        # 在所有图中绘制O->A路径
        for ax in axes:
            draw_path(ax, path_OA, color='blue', linewidth=3, alpha=0.8,
                      label=f'O->A, 距离: {path_length_OA:.2f}, 安全: {"是" if is_safe_OA else "否"}',
                      show_points=(ax == ax1))  # 只在第一个图中显示路径点

        # 在第一个图中添加图例和额外信息
        ax1.text(0.02, 0.98,
                 f"距离: {path_length_OA:.2f}\n安全: {'是' if is_safe_OA else '否'}\n时间: {computation_time_OA:.2f}秒",
                 transform=ax1.transAxes, fontsize=9,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

        print(f"  O->A: 距离={path_length_OA:.2f}, 安全={is_safe_OA}")
        print(f"     计算时间={computation_time_OA:.2f}秒, 适应度={fitness_OA:.2f}")
    else:
        print(f"  O->A: 未找到有效路径")
        results['O->A'] = {'path': None, 'length': 0, 'safe': False}

    # 计算O->B路径
    print("\n正在计算O->B路径 (PSO+RRT混合算法，安全距离: 10单位)...")
    start, end = all_key_points[1]['O'], all_key_points[1]['B']
    hybrid_planner = HybridPSORRTPlanner(start, end, all_obstacles[1],
                                         num_particles=50, max_iter=100,
                                         safety_distance=10)

    start_time = time.time()
    path_OB, fitness_OB = hybrid_planner.optimize(intermediate_points=7, use_rrt_guide=True)
    computation_time_OB = time.time() - start_time

    if path_OB:
        path_length_OB = hybrid_planner.path_length(path_OB)
        is_safe_OB = hybrid_planner.check_path_safety(path_OB)
        results['O->B'] = {'path': path_OB, 'length': path_length_OB,
                           'fitness': fitness_OB, 'time': computation_time_OB,
                           'safe': is_safe_OB}

        # 在所有图中绘制O->B路径
        for ax in axes:
            draw_path(ax, path_OB, color='green', linewidth=3, alpha=0.8,
                      label=f'O->B, 距离: {path_length_OB:.2f}, 安全: {"是" if is_safe_OB else "否"}',
                      show_points=(ax == ax2))  # 只在第二个图中显示路径点

        # 在第二个图中添加图例和额外信息
        ax2.text(0.02, 0.98,
                 f"距离: {path_length_OB:.2f}\n安全: {'是' if is_safe_OB else '否'}\n时间: {computation_time_OB:.2f}秒",
                 transform=ax2.transAxes, fontsize=9,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

        print(f"  O->B: 距离={path_length_OB:.2f}, 安全={is_safe_OB}")
        print(f"     计算时间={computation_time_OB:.2f}秒, 适应度={fitness_OB:.2f}")
    else:
        print(f"  O->B: 未找到有效路径")
        results['O->B'] = {'path': None, 'length': 0, 'safe': False}

    # 计算O->C路径
    print("\n正在计算O->C路径 (PSO+RRT混合算法，安全距离: 10单位)...")
    start, end = all_key_points[2]['O'], all_key_points[2]['C']
    hybrid_planner = HybridPSORRTPlanner(start, end, all_obstacles[2],
                                         num_particles=50, max_iter=100,
                                         safety_distance=10)

    start_time = time.time()
    path_OC, fitness_OC = hybrid_planner.optimize(intermediate_points=7, use_rrt_guide=True)
    computation_time_OC = time.time() - start_time

    if path_OC:
        path_length_OC = hybrid_planner.path_length(path_OC)
        is_safe_OC = hybrid_planner.check_path_safety(path_OC)
        results['O->C'] = {'path': path_OC, 'length': path_length_OC,
                           'fitness': fitness_OC, 'time': computation_time_OC,
                           'safe': is_safe_OC}

        # 在所有图中绘制O->C路径
        for ax in axes:
            draw_path(ax, path_OC, color='orange', linewidth=3, alpha=0.8,
                      label=f'O->C, 距离: {path_length_OC:.2f}, 安全: {"是" if is_safe_OC else "否"}',
                      show_points=(ax == ax3))  # 只在第三个图中显示路径点

        # 在第三个图中添加图例和额外信息
        ax3.text(0.02, 0.98,
                 f"距离: {path_length_OC:.2f}\n安全: {'是' if is_safe_OC else '否'}\n时间: {computation_time_OC:.2f}秒",
                 transform=ax3.transAxes, fontsize=9,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        print(f"  O->C: 距离={path_length_OC:.2f}, 安全={is_safe_OC}")
        print(f"     计算时间={computation_time_OC:.2f}秒, 适应度={fitness_OC:.2f}")
    else:
        print(f"  O->C: 未找到有效路径")
        results['O->C'] = {'path': None, 'length': 0, 'safe': False}

    # 计算O->A->B->C->O的TSP路径
    print("\n正在计算O->A->B->C->O路径...")
    tsp_points = [all_key_points[3]['O'], all_key_points[3]['A'], all_key_points[3]['B'], all_key_points[3]['C']]
    point_names = ['O', 'A', 'B', 'C']

    # 第一步：计算所有点对之间的最短路径
    print("第一步：计算所有点对之间的最短路径...")
    pairwise_paths = {}
    pairwise_distances = {}

    # 计算每对点之间的最短路径
    for i in range(len(tsp_points)):
        for j in range(i + 1, len(tsp_points)):
            start_point = tsp_points[i]
            end_point = tsp_points[j]
            start_name = point_names[i]
            end_name = point_names[j]
            pair_name = f"{start_name}->{end_name}"

            print(f"  计算{pair_name}...")

            # 创建规划器计算最短路径
            planner = HybridPSORRTPlanner(start_point, end_point, all_obstacles[3],
                                          num_particles=50, max_iter=100,
                                          safety_distance=10)

            # 运行混合优化
            path, fitness = planner.optimize(intermediate_points=7, use_rrt_guide=True)

            if path and planner.check_path_safety(path):
                path_length = planner.path_length(path)
                pairwise_paths[(i, j)] = path
                pairwise_paths[(j, i)] = list(reversed(path))  # 反向路径
                pairwise_distances[(i, j)] = path_length
                pairwise_distances[(j, i)] = path_length

                print(f"    {pair_name}: 距离={path_length:.2f}, 安全=是")
            else:
                print(f"    {pair_name}: 未找到安全路径")
                # 如果找不到安全路径，使用直线距离作为估计（但标记为不安全）
                dx = end_point[0] - start_point[0]
                dy = end_point[1] - start_point[1]
                straight_distance = math.sqrt(dx ** 2 + dy ** 2)
                pairwise_distances[(i, j)] = straight_distance * 2  # 惩罚因子
                pairwise_distances[(j, i)] = straight_distance * 2

    # 第二步：基于最短路径距离计算TSP最优回路
    print("\n第二步：计算TSP最优回路...")
    min_distance = float('inf')
    best_order = None

    # 尝试所有可能的顺序（O是起点和终点）
    permutations = list(itertools.permutations([1, 2, 3]))  # A, B, C的排列

    for perm_idx, perm in enumerate(permutations):
        # 顺序为: O -> perm[0] -> perm[1] -> perm[2] -> O
        order = [0] + list(perm) + [0]  # 0代表O点

        total_distance = 0

        # 计算这个顺序的总距离
        for i in range(len(order) - 1):
            from_idx = order[i]
            to_idx = order[i + 1]

            # 获取距离
            if from_idx < to_idx:
                key = (from_idx, to_idx)
            else:
                key = (to_idx, from_idx)

            if key in pairwise_distances:
                total_distance += pairwise_distances[key]
            else:
                # 如果没有计算过，使用欧氏距离估计
                dx = tsp_points[to_idx][0] - tsp_points[from_idx][0]
                dy = tsp_points[to_idx][1] - tsp_points[from_idx][1]
                total_distance += math.sqrt(dx ** 2 + dy ** 2)

        # 记录最优顺序
        if total_distance < min_distance:
            min_distance = total_distance
            best_order = order

    print(f"  最优顺序: {'->'.join(point_names[i] for i in best_order)}")
    print(f"  理论最短距离: {min_distance:.2f}")

    # 第三步：按最优顺序拼接实际路径
    print("\n第三步：按最优顺序生成完整路径...")
    full_path = []
    total_actual_distance = 0
    all_segments_safe = True

    for i in range(len(best_order) - 1):
        from_idx = best_order[i]
        to_idx = best_order[i + 1]
        from_name = point_names[from_idx]
        to_name = point_names[to_idx]

        print(f"  生成{from_name}->{to_name}段路径...")

        # 获取或重新计算这段路径
        if from_idx < to_idx:
            key = (from_idx, to_idx)
        else:
            key = (to_idx, from_idx)

        if key in pairwise_paths:
            segment_path = pairwise_paths[key]
            if from_idx > to_idx:  # 如果是反向，需要反转路径
                segment_path = list(reversed(segment_path))
        else:
            # 重新计算这段路径
            planner = HybridPSORRTPlanner(tsp_points[from_idx], tsp_points[to_idx], all_obstacles[3],
                                          num_particles=50, max_iter=100,
                                          safety_distance=10)
            segment_path, _ = planner.optimize(intermediate_points=7, use_rrt_guide=True)

        if segment_path and len(segment_path) > 1:
            segment_length = 0
            # 计算实际长度
            for j in range(len(segment_path) - 1):
                dx = segment_path[j + 1][0] - segment_path[j][0]
                dy = segment_path[j + 1][1] - segment_path[j][1]
                segment_length += math.sqrt(dx ** 2 + dy ** 2)

            total_actual_distance += segment_length

            # 检查这段路径是否安全
            planner_check = HybridPSORRTPlanner(tsp_points[from_idx], tsp_points[to_idx], all_obstacles[3],
                                                safety_distance=10)
            segment_safe = planner_check.check_path_safety(segment_path)

            if not segment_safe:
                all_segments_safe = False
                print(f"  警告：{from_name}->{to_name}段路径不安全！")

            # 拼接路径（避免重复点）
            if i == 0:
                full_path = segment_path
            else:
                full_path.extend(segment_path[1:])  # 跳过第一个点（与上个路径的最后一个点相同）

            print(f"    {from_name}->{to_name}: 实际距离={segment_length:.2f}, 安全={segment_safe}")
        else:
            all_segments_safe = False
            print(f"    {from_name}->{to_name}: 无法生成路径")

    if full_path and all_segments_safe:
        results['O->A->B->C->O'] = {'path': full_path, 'length': total_actual_distance, 'safe': True}

        # 在第四个图中绘制TSP路径
        draw_path(ax4, full_path, color='purple', linewidth=3, alpha=0.8,
                  label=f'O->A->B->C->O, 距离: {total_actual_distance:.2f}, 安全: 是',
                  show_points=True)

        # 在第四个图中添加图例和额外信息
        ax4.text(0.02, 0.98,
                 f"距离: {total_actual_distance:.2f}\n安全: 是\n顺序: {'->'.join(point_names[i] for i in best_order)}",
                 transform=ax4.transAxes, fontsize=9,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lavender', alpha=0.8))

        print(f"\nTSP路径生成成功！")
        print(f"  实际总距离: {total_actual_distance:.2f}")
        print(f"  所有段都安全: 是")
    else:
        print("\n警告：无法生成完整的TSP路径！")
        results['O->A->B->C->O'] = {'path': None, 'length': 0, 'safe': False}

    # 为每个子图添加图例
    for ax in axes:
        # 创建通用的图例元素
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='red',
                   markersize=8, markeredgecolor='black', markeredgewidth=1.5,
                   label='起点 O(0,0)'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='blue',
                   markersize=8, markeredgecolor='black', markeredgewidth=1.5,
                   label='目标点 A(300,300)'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='green',
                   markersize=8, markeredgecolor='black', markeredgewidth=1.5,
                   label='目标点 B(100,700)'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='orange',
                   markersize=8, markeredgecolor='black', markeredgewidth=1.5,
                   label='目标点 C(700,640)'),
            patches.Patch(facecolor='lightgray', edgecolor='black', alpha=0.7,
                          label='障碍物区域'),
            Line2D([0], [0], color='red', alpha=0.5, linewidth=1.5, linestyle='--',
                   label='安全边界 (10单位)')
        ]

        # 添加路径线条到图例
        path_lines = [line for line in ax.get_lines() if len(line.get_xdata()) > 10]

        # 合并所有图例元素
        all_legend_elements = legend_elements + path_lines

        # 创建图例
        ax.legend(handles=all_legend_elements,
                  loc='upper right', fontsize=7, ncol=2)

    # 添加整体标题
    fig.suptitle('机器人避障路径规划 - PSO+RRT混合算法 (安全距离: 10单位)',
                 fontsize=16, fontweight='bold', y=0.98)

    # 添加算法信息
    info_text = "算法: PSO+RRT混合路径规划\n"
    info_text += "安全距离: 10单位\n"
    info_text += "粒子数: 50, 迭代次数: 100\n"
    info_text += "RRT迭代: 3000, 中间点: 7"

    fig.text(0.02, 0.02, info_text, fontsize=10,
             verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])  # 为整体标题留出空间
    plt.show()

    # 打印结果汇总
    print("\n" + "=" * 60)
    print("混合算法计算结果汇总 (安全距离: 10单位)")
    print("=" * 60)
    for path_name, data in results.items():
        if data['path'] is not None:
            if 'time' in data:
                print(f"{path_name}: 距离={data['length']:.2f}, 安全={data['safe']}, "
                      f"计算时间={data['time']:.2f}秒")
            else:
                print(f"{path_name}: 距离={data['length']:.2f}, 安全={data['safe']}")
        else:
            print(f"{path_name}: 未找到可行路径")

    # 统计成功路径
    successful_paths = [name for name, data in results.items()
                        if data['path'] is not None and data['safe']]
    print(f"\n成功找到的安全路径: {len(successful_paths)}/{len(results)}")

    return results


# 运行求解
if __name__ == "__main__":
    print("=" * 60)
    print("机器人避障路径规划 - PSO+RRT混合算法 (安全距离: 10单位)")
    print("=" * 60)
    print("约束条件:")
    print("1. 机器人必须与障碍物保持至少10个单位的距离")
    print("2. 如果违反安全距离约束，机器人将发生碰撞")
    print("3. 碰撞发生时，机器人无法完成行走")
    print("=" * 60)

    # 运行混合算法
    results = solve_problem_with_hybrid()