# map_planner_fixed.py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from scipy.spatial.distance import cdist
import random
import math
from typing import List, Tuple, Dict, Any
import warnings

warnings.filterwarnings('ignore')


# 改进的障碍物碰撞检测和距离计算函数
class ObstacleChecker:
    """障碍物检测器"""

    def __init__(self, obstacles):
        self.obstacles = obstacles

    def convert_to_array(self, point):
        """确保点是numpy数组"""
        if isinstance(point, tuple) or isinstance(point, list):
            return np.array(point, dtype=np.float64)
        return point

    def point_to_segment_distance(self, p, a, b):
        """计算点到线段的距离"""
        # 确保输入是numpy数组
        p = self.convert_to_array(p)
        a = self.convert_to_array(a)
        b = self.convert_to_array(b)

        if np.array_equal(a, b):
            return np.linalg.norm(p - a)

        ap = p - a
        ab = b - a
        t = np.dot(ap, ab) / np.dot(ab, ab)
        t = max(0, min(1, t))

        projection = a + t * ab
        return np.linalg.norm(p - projection)

    def point_to_circle_distance(self, p, center, radius):
        """计算点到圆的距离（正值表示外部，负值表示内部）"""
        p = self.convert_to_array(p)
        center = self.convert_to_array(center)
        return np.linalg.norm(p - center) - radius

    def point_to_polygon_distance(self, p, vertices):
        """计算点到多边形的距离（正值表示外部，负值表示内部）"""
        p = self.convert_to_array(p)
        # 转换顶点为numpy数组
        verts = [self.convert_to_array(v) for v in vertices]

        # 首先检查点是否在多边形内部
        if self.point_in_polygon(p, verts):
            # 点在多边形内部，返回负的距离（表示需要向外移动）
            # 计算到最近边的距离
            min_dist = float('inf')
            n = len(verts)
            for i in range(n):
                a = verts[i]
                b = verts[(i + 1) % n]
                dist = self.point_to_segment_distance(p, a, b)
                min_dist = min(min_dist, dist)
            return -min_dist

        # 点在多边形外部，计算到最近边的距离
        min_dist = float('inf')
        n = len(verts)
        for i in range(n):
            a = verts[i]
            b = verts[(i + 1) % n]
            dist = self.point_to_segment_distance(p, a, b)
            min_dist = min(min_dist, dist)
        return min_dist

    def point_in_polygon(self, p, vertices):
        """判断点是否在多边形内部"""
        x, y = p
        n = len(vertices)
        inside = False

        for i in range(n):
            x1, y1 = vertices[i]
            x2, y2 = vertices[(i + 1) % n]

            # 检查点是否在边的水平线上方
            y_intersect = (y > min(y1, y2)) and (y <= max(y1, y2))

            if y_intersect:
                # 计算交点x坐标
                if x1 == x2:  # 垂直边
                    if x <= x1:
                        inside = not inside
                else:
                    x_intersect = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                    if x <= x_intersect:
                        inside = not inside

        return inside

    def is_line_crossing_obstacle(self, start, end, min_distance=10):
        """检查直线段是否穿越障碍物"""
        # 首先检查线段的起点和终点是否在障碍物内部
        start_array = self.convert_to_array(start)
        end_array = self.convert_to_array(end)

        for obs in self.obstacles:
            if obs['type'] == 'circle':
                # 检查起点和终点是否在圆内
                start_dist = self.point_to_circle_distance(start_array, obs['center'], obs['radius'])
                end_dist = self.point_to_circle_distance(end_array, obs['center'], obs['radius'])

                if start_dist < 0 or end_dist < 0:
                    return True

                # 检查线段是否与圆相交
                # 计算圆心到线段的最近距离
                center = self.convert_to_array(obs['center'])
                radius = obs['radius']

                # 计算圆心到线段的最近点
                ab = end_array - start_array
                t = np.dot(center - start_array, ab) / np.dot(ab, ab)
                t = max(0, min(1, t))
                closest_point = start_array + t * ab
                dist_to_center = np.linalg.norm(closest_point - center)

                # 如果最近距离小于半径+安全距离，说明相交
                if dist_to_center < radius + min_distance:
                    # 还需要检查最近点是否在线段上
                    if 0 <= t <= 1:
                        return True
            else:
                # 多边形障碍物
                vertices = [self.convert_to_array(v) for v in obs['vertices']]

                # 检查起点和终点是否在多边形内部
                if self.point_in_polygon(start_array, vertices) or \
                        self.point_in_polygon(end_array, vertices):
                    return True

                # 检查线段是否与多边形的任何边相交
                n = len(vertices)
                for i in range(n):
                    a = vertices[i]
                    b = vertices[(i + 1) % n]

                    if self.do_lines_intersect(start_array, end_array, a, b):
                        return True

        return False

    def do_lines_intersect(self, p1, p2, p3, p4):
        """检查两条线段是否相交"""

        def orientation(px, py, qx, qy, rx, ry):
            val = (qy - py) * (rx - qx) - (qx - px) * (ry - qy)
            if val == 0:
                return 0  # 共线
            return 1 if val > 0 else 2  # 顺时针或逆时针

        def on_segment(px, py, qx, qy, rx, ry):
            return (min(px, rx) <= qx <= max(px, rx) and
                    min(py, ry) <= qy <= max(py, ry))

        o1 = orientation(p1[0], p1[1], p2[0], p2[1], p3[0], p3[1])
        o2 = orientation(p1[0], p1[1], p2[0], p2[1], p4[0], p4[1])
        o3 = orientation(p3[0], p3[1], p4[0], p4[1], p1[0], p1[1])
        o4 = orientation(p3[0], p3[1], p4[0], p4[1], p2[0], p2[1])

        if o1 != o2 and o3 != o4:
            return True

        if o1 == 0 and on_segment(p1[0], p1[1], p3[0], p3[1], p2[0], p2[1]):
            return True
        if o2 == 0 and on_segment(p1[0], p1[1], p4[0], p4[1], p2[0], p2[1]):
            return True
        if o3 == 0 and on_segment(p3[0], p3[1], p1[0], p1[1], p4[0], p4[1]):
            return True
        if o4 == 0 and on_segment(p3[0], p3[1], p2[0], p2[1], p4[0], p4[1]):
            return True

        return False

    def check_path_safety(self, start, end, min_distance=10):
        """检查路径段是否安全（考虑安全距离）"""
        # 采样检查路径上的点
        num_samples = 50
        for i in range(num_samples + 1):
            t = i / num_samples
            point = start * (1 - t) + end

            for obs in self.obstacles:
                if obs['type'] == 'circle':
                    center = self.convert_to_array(obs['center'])
                    radius = obs['radius']
                    dist = np.linalg.norm(point - center) - radius
                    if dist < min_distance:
                        return False
                else:
                    vertices = [self.convert_to_array(v) for v in obs['vertices']]
                    # 对于多边形，我们计算点到多边形的最短距离
                    if self.point_in_polygon(point, vertices):
                        return False

                    # 计算到各边的最短距离
                    min_edge_dist = float('inf')
                    n = len(vertices)
                    for j in range(n):
                        a = vertices[j]
                        b = vertices[(j + 1) % n]
                        dist = self.point_to_segment_distance(point, a, b)
                        min_edge_dist = min(min_edge_dist, dist)

                    if min_edge_dist < min_distance:
                        return False

        return True


# 改进的粒子群算法路径规划器
class PSOPathPlanner:
    """粒子群算法路径规划器"""

    def __init__(self, obstacles, start, goal,
                 max_iter=200, pop_size=50,
                 w=0.8, c1=1.5, c2=1.5,
                 min_turn_radius=10.0):
        """
        初始化路径规划器

        参数:
        - obstacles: 障碍物列表
        - start: 起点坐标
        - goal: 终点坐标
        - max_iter: 最大迭代次数
        - pop_size: 种群大小
        - w: 惯性权重
        - c1, c2: 学习因子
        - min_turn_radius: 最小转弯半径
        """
        self.obstacles = obstacles
        self.start = np.array(start, dtype=np.float64)
        self.goal = np.array(goal, dtype=np.float64)
        self.max_iter = max_iter
        self.pop_size = pop_size
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.min_turn_radius = min_turn_radius

        self.obstacle_checker = ObstacleChecker(obstacles)

        # 搜索空间边界
        self.x_min, self.x_max = 0, 800
        self.y_min, self.y_max = 0, 800

        # 初始化粒子
        self.dim = 4  # 2个中间点，每个点有x,y坐标

    def initialize_particles(self):
        """初始化粒子群，尝试生成避开障碍物的初始路径"""
        particles = []
        velocities = []

        # 生成一些启发式的初始点
        heuristic_points = self.generate_heuristic_points()

        for _ in range(self.pop_size):
            # 尝试生成合理的初始点
            particle = []
            attempts = 0
            max_attempts = 10

            while attempts < max_attempts:
                particle = []
                # 以一定概率使用启发式点
                if random.random() < 0.3 and heuristic_points:
                    # 使用启发式点
                    for point in heuristic_points[:self.dim // 2]:
                        x = point[0] + random.uniform(-50, 50)
                        y = point[1] + random.uniform(-50, 50)
                        x = max(self.x_min, min(self.x_max, x))
                        y = max(self.y_min, min(self.y_max, y))
                        particle.extend([x, y])
                else:
                    # 随机生成点，但尝试避开障碍物区域
                    for _ in range(self.dim // 2):
                        valid_point = False
                        point_attempts = 0

                        while not valid_point and point_attempts < 5:
                            x = random.uniform(self.x_min, self.x_max)
                            y = random.uniform(self.y_min, self.y_max)

                            # 检查点是否在障碍物内部
                            point_valid = True
                            for obs in self.obstacles:
                                if obs['type'] == 'circle':
                                    dist = self.obstacle_checker.point_to_circle_distance(
                                        (x, y), obs['center'], obs['radius'])
                                    if dist < 10:  # 太靠近障碍物
                                        point_valid = False
                                        break
                                else:
                                    vertices = [np.array(v, dtype=np.float64) for v in obs['vertices']]
                                    if self.obstacle_checker.point_in_polygon((x, y), vertices):
                                        point_valid = False
                                        break

                            if point_valid:
                                particle.extend([x, y])
                                valid_point = True
                            point_attempts += 1

                        if not valid_point:
                            # 如果找不到有效点，使用随机点
                            x = random.uniform(self.x_min, self.x_max)
                            y = random.uniform(self.y_min, self.y_max)
                            particle.extend([x, y])

                # 检查生成的路径是否大致可行
                if len(particle) == self.dim:
                    points = self.decode_particle(np.array(particle))
                    # 简单检查：确保中间点不在起点和终点的连线附近（避免退化路径）
                    if len(points) >= 3:
                        valid = True
                        for i in range(1, len(points) - 1):
                            if np.linalg.norm(points[i] - self.start) < 10 or \
                                    np.linalg.norm(points[i] - self.goal) < 10:
                                valid = False
                                break
                        if valid:
                            break

                attempts += 1

            # 如果仍然没有有效粒子，使用随机点
            if len(particle) < self.dim:
                particle = []
                for _ in range(self.dim // 2):
                    x = random.uniform(self.x_min, self.x_max)
                    y = random.uniform(self.y_min, self.y_max)
                    particle.extend([x, y])

            # 随机初始化速度
            velocity = []
            for _ in range(self.dim):
                velocity.append(random.uniform(-30, 30))

            particles.append(np.array(particle, dtype=np.float64))
            velocities.append(np.array(velocity, dtype=np.float64))

        return particles, velocities

    def generate_heuristic_points(self):
        """生成启发式路径点"""
        points = []

        # 简单的启发式：在起点和终点的中间区域生成点
        mid_x = (self.start[0] + self.goal[0]) / 2
        mid_y = (self.start[1] + self.goal[1]) / 2

        # 生成几个候选点
        candidate_points = [
            (mid_x, mid_y),
            (mid_x + 100, mid_y),
            (mid_x - 100, mid_y),
            (mid_x, mid_y + 100),
            (mid_x, mid_y - 100),
            (mid_x + 100, mid_y + 100),
            (mid_x - 100, mid_y - 100)
        ]

        # 过滤掉在障碍物内部的点
        for point in candidate_points:
            point_valid = True
            for obs in self.obstacles:
                if obs['type'] == 'circle':
                    dist = self.obstacle_checker.point_to_circle_distance(
                        point, obs['center'], obs['radius'])
                    if dist < 20:  # 保持安全距离
                        point_valid = False
                        break
                else:
                    vertices = [np.array(v, dtype=np.float64) for v in obs['vertices']]
                    if self.obstacle_checker.point_in_polygon(point, vertices):
                        point_valid = False
                        break

            if point_valid:
                points.append(point)

        return points

    def decode_particle(self, particle):
        """解码粒子为路径点序列"""
        # 粒子包含两个中间点，加上起点和终点
        points = [self.start]

        # 解码中间点
        for i in range(0, self.dim, 2):
            x = particle[i]
            y = particle[i + 1]

            # 约束在边界内
            x = max(self.x_min, min(self.x_max, x))
            y = max(self.y_min, min(self.y_max, y))

            points.append(np.array([x, y], dtype=np.float64))

        points.append(self.goal)
        return points

    def smooth_path_with_arcs(self, points, radius=None):
        """使用圆弧平滑路径"""
        if radius is None:
            radius = self.min_turn_radius

        smoothed_path = []
        segment_info = []

        # 第一个点是起点
        smoothed_path.append(points[0])

        for i in range(1, len(points) - 1):
            prev_point = points[i - 1]
            curr_point = points[i]
            next_point = points[i + 1]

            # 方向向量
            v1 = curr_point - prev_point
            v2 = next_point - curr_point

            # 归一化
            v1_norm = np.linalg.norm(v1)
            v2_norm = np.linalg.norm(v2)

            if v1_norm == 0 or v2_norm == 0:
                # 点重合，跳过圆弧
                smoothed_path.append(curr_point)
                continue

            v1_unit = v1 / v1_norm
            v2_unit = v2 / v2_norm

            # 计算转弯角度
            dot_product = np.dot(v1_unit, v2_unit)
            dot_product = max(-1, min(1, dot_product))  # 防止数值误差
            angle = math.acos(dot_product)

            if angle < 0.1:  # 角度很小，近似直线
                smoothed_path.append(curr_point)
                continue

            # 计算圆弧参数
            # 使用外切圆方法
            d = radius / math.tan(angle / 2)

            # 限制d不超过线段长度的一半
            d = min(d, v1_norm / 2, v2_norm / 2)

            # 圆弧起点和终点
            arc_start = curr_point - v1_unit * d
            arc_end = curr_point + v2_unit * d

            # 检查距离是否足够
            if np.linalg.norm(arc_start - prev_point) < 0.1 or np.linalg.norm(next_point - arc_end) < 0.1:
                smoothed_path.append(curr_point)
                continue

            # 计算圆心
            # 法向量
            n = np.array([-v1_unit[1], v1_unit[0]])
            center = arc_start + n * radius

            # 计算圆弧角度范围
            start_angle = math.atan2(arc_start[1] - center[1], arc_start[0] - center[0])
            end_angle = math.atan2(arc_end[1] - center[1], arc_end[0] - center[0])

            # 确保角度方向正确
            cross_product = v1_unit[0] * v2_unit[1] - v1_unit[1] * v2_unit[0]
            if cross_product < 0:
                # 顺时针
                if end_angle > start_angle:
                    end_angle -= 2 * math.pi
            else:
                # 逆时针
                if end_angle < start_angle:
                    end_angle += 2 * math.pi

            # 添加直线段
            if len(smoothed_path) == 0 or not np.array_equal(smoothed_path[-1], arc_start):
                segment_info.append({
                    'type': 'line',
                    'start': smoothed_path[-1].copy(),
                    'end': arc_start.copy(),
                    'length': np.linalg.norm(arc_start - smoothed_path[-1])
                })
                smoothed_path.append(arc_start)

            # 添加圆弧
            arc_length = abs(radius * (end_angle - start_angle))
            segment_info.append({
                'type': 'arc',
                'start': arc_start.copy(),
                'end': arc_end.copy(),
                'center': center.copy(),
                'radius': radius,
                'start_angle': start_angle,
                'end_angle': end_angle,
                'length': arc_length
            })
            smoothed_path.append(arc_end)

        # 添加最后一段直线
        if len(smoothed_path) > 0 and not np.array_equal(smoothed_path[-1], self.goal):
            segment_info.append({
                'type': 'line',
                'start': smoothed_path[-1].copy(),
                'end': self.goal.copy(),
                'length': np.linalg.norm(self.goal - smoothed_path[-1])
            })
            smoothed_path.append(self.goal)

        return smoothed_path, segment_info

    def calculate_path_length(self, segment_info):
        """计算路径总长度"""
        total_length = 0
        for segment in segment_info:
            total_length += segment['length']
        return total_length

    def calculate_path_time(self, segment_info):
        """计算路径总时间"""
        v0 = 5.0  # 直线速度

        total_time = 0
        for segment in segment_info:
            if segment['type'] == 'line':
                total_time += segment['length'] / v0
            else:  # arc
                rho = segment['radius']
                # 转弯速度公式
                v = v0 / (1 + math.exp(10 - 0.1 * rho ** 2))
                total_time += segment['length'] / v

        return total_time

    def check_path_validity(self, points, segment_info):
        """检查路径有效性"""
        # 检查路径点是否在边界内
        for point in points:
            if (point[0] < self.x_min - 1 or point[0] > self.x_max + 1 or
                    point[1] < self.y_min - 1 or point[1] > self.y_max + 1):
                return False

        # 检查障碍物碰撞
        for segment in segment_info:
            if segment['type'] == 'line':
                # 使用改进的碰撞检测
                if self.obstacle_checker.is_line_crossing_obstacle(
                        segment['start'], segment['end'], min_distance=10):
                    return False

                # 额外检查路径安全性
                if not self.obstacle_checker.check_path_safety(
                        segment['start'], segment['end'], min_distance=10):
                    return False
            else:  # arc
                # 对圆弧采样检查
                center = segment['center']
                radius = segment['radius']
                start_angle = segment['start_angle']
                end_angle = segment['end_angle']

                num_samples = 30
                for i in range(num_samples + 1):
                    angle = start_angle + (end_angle - start_angle) * i / num_samples
                    point = np.array([
                        center[0] + radius * math.cos(angle),
                        center[1] + radius * math.sin(angle)
                    ])

                    # 检查每个障碍物
                    for obs in self.obstacles:
                        if obs['type'] == 'circle':
                            dist = np.linalg.norm(point - np.array(obs['center'])) - obs['radius']
                            if dist < 10:
                                return False
                        else:
                            vertices = [np.array(v, dtype=np.float64) for v in obs['vertices']]
                            # 检查点是否在多边形内部
                            if self.obstacle_checker.point_in_polygon(point, vertices):
                                return False

                            # 检查到多边形边的距离
                            min_edge_dist = float('inf')
                            n = len(vertices)
                            for j in range(n):
                                a = vertices[j]
                                b = vertices[(j + 1) % n]
                                dist = self.obstacle_checker.point_to_segment_distance(point, a, b)
                                min_edge_dist = min(min_edge_dist, dist)

                            if min_edge_dist < 10:
                                return False

        return True

    def fitness(self, particle, mode='distance'):
        """计算适应度值（越小越好）"""
        # 解码粒子
        points = self.decode_particle(particle)

        # 平滑路径
        try:
            smoothed_points, segment_info = self.smooth_path_with_arcs(points)
        except:
            return float('inf')

        # 检查路径有效性
        if not self.check_path_validity(smoothed_points, segment_info):
            return float('inf')

        # 计算适应度
        if mode == 'distance':
            return self.calculate_path_length(segment_info)
        else:  # 'time'
            return self.calculate_path_time(segment_info)

    def optimize(self, mode='distance'):
        """执行粒子群优化"""
        print("初始化粒子群...")
        # 初始化
        particles, velocities = self.initialize_particles()
        personal_best = particles.copy()

        # 先计算所有粒子的适应度
        print("计算初始适应度...")
        personal_best_fitness = []
        valid_count = 0
        for p in particles:
            fitness_val = self.fitness(p, mode)
            personal_best_fitness.append(fitness_val)
            if fitness_val < float('inf'):
                valid_count += 1

        print(f"初始种群中有效路径: {valid_count}/{self.pop_size}")

        # 全局最优
        best_idx = np.argmin(personal_best_fitness)
        global_best = particles[best_idx].copy()
        global_best_fitness = personal_best_fitness[best_idx]

        print(f"初始最优适应度: {global_best_fitness:.2f}")

        # 如果没有有效路径，增加惩罚项
        if valid_count == 0:
            print("警告：没有找到初始有效路径，将调整搜索策略...")
            # 降低适应度标准，先找到可行的路径
            for i in range(self.pop_size):
                points = self.decode_particle(particles[i])
                # 简单计算路径长度作为初始适应度
                total_length = 0
                for j in range(len(points) - 1):
                    total_length += np.linalg.norm(points[j + 1] - points[j])
                personal_best_fitness[i] = total_length

            best_idx = np.argmin(personal_best_fitness)
            global_best = particles[best_idx].copy()
            global_best_fitness = personal_best_fitness[best_idx]

        # 迭代优化
        fitness_history = []

        for iteration in range(self.max_iter):
            print(f"\r迭代 {iteration + 1}/{self.max_iter}, 当前最优: {global_best_fitness:.2f}", end="")

            for i in range(self.pop_size):
                # 更新速度
                r1 = random.random()
                r2 = random.random()

                velocities[i] = (
                        self.w * velocities[i] +
                        self.c1 * r1 * (personal_best[i] - particles[i]) +
                        self.c2 * r2 * (global_best - particles[i])
                )

                # 速度限制
                max_velocity = 30  # 降低最大速度，避免震荡
                velocities[i] = np.clip(velocities[i], -max_velocity, max_velocity)

                # 更新位置
                particles[i] += velocities[i]

                # 边界处理
                for j in range(0, self.dim, 2):
                    particles[i][j] = max(self.x_min, min(self.x_max, particles[i][j]))
                    particles[i][j + 1] = max(self.y_min, min(self.y_max, particles[i][j + 1]))

                # 计算适应度
                current_fitness = self.fitness(particles[i], mode)

                # 更新个体最优
                if current_fitness < personal_best_fitness[i]:
                    personal_best[i] = particles[i].copy()
                    personal_best_fitness[i] = current_fitness

                    # 更新全局最优
                    if current_fitness < global_best_fitness:
                        global_best = particles[i].copy()
                        global_best_fitness = current_fitness

            fitness_history.append(global_best_fitness)

        print(f"\n优化完成，最终适应度: {global_best_fitness:.2f}")

        # 解码最优路径
        best_points = self.decode_particle(global_best)
        best_smoothed_points, best_segment_info = self.smooth_path_with_arcs(best_points)

        return {
            'path_points': best_smoothed_points,
            'segment_info': best_segment_info,
            'total_length': self.calculate_path_length(best_segment_info),
            'total_time': self.calculate_path_time(best_segment_info),
            'fitness_history': fitness_history,
            'best_particle': global_best
        }


# 测试主程序
def test_main():
    """测试主程序"""
    print("=" * 60)
    print("机器人避障路径规划系统（改进版）")
    print("=" * 60)

    # 导入地图生成函数
    from map import plot_obstacles_with_points

    # 生成地图
    print("正在生成地图...")
    fig, ax, obstacles, key_points = plot_obstacles_with_points()

    # 确保关键点是元组格式
    key_points = {
        'O': (0.0, 0.0),
        'A': (300.0, 300.0),
        'B': (100.0, 700.0),
        'C': (700.0, 640.0)
    }

    # 测试单个路径
    task_name = "O→A"
    start = key_points['O']
    goal = key_points['A']

    print(f"\n测试路径: {task_name}")
    print(f"起点: {start}")
    print(f"终点: {goal}")

    # 创建规划器
    planner = PSOPathPlanner(
        obstacles=obstacles,
        start=start,
        goal=goal,
        max_iter=100,  # 增加迭代次数以提高质量
        pop_size=50,
        min_turn_radius=15
    )

    # 1. 最短路径规划
    print("\n寻找最短路径...")
    result_distance = planner.optimize(mode='distance')

    if result_distance['total_length'] < float('inf'):
        print(f"最短路径长度: {result_distance['total_length']:.2f}")
        print(f"最短路径时间: {result_distance['total_time']:.2f}秒")

        # 绘制路径
        path_points = result_distance['path_points']
        x_coords = [p[0] for p in path_points]
        y_coords = [p[1] for p in path_points]

        ax.plot(x_coords, y_coords, 'b-', linewidth=3, label='最短路径', alpha=0.8)
        ax.scatter(x_coords[1:-1], y_coords[1:-1], color='blue', s=40, alpha=0.8)

        # 绘制圆弧的圆心
        for segment in result_distance['segment_info']:
            if segment['type'] == 'arc':
                center = segment['center']
                radius = segment['radius']
                ax.plot(center[0], center[1], 'rx', markersize=8)
                circle = patches.Circle(center, radius, fill=False,
                                        edgecolor='red', linestyle='--', alpha=0.5)
                ax.add_patch(circle)

        # 2. 最短时间路径规划
        print("\n寻找最短时间路径...")
        result_time = planner.optimize(mode='time')

        if result_time['total_length'] < float('inf'):
            print(f"最短时间路径长度: {result_time['total_length']:.2f}")
            print(f"最短时间路径时间: {result_time['total_time']:.2f}秒")

            # 绘制时间最优路径
            path_points = result_time['path_points']
            x_coords = [p[0] for p in path_points]
            y_coords = [p[1] for p in path_points]

            ax.plot(x_coords, y_coords, 'g--', linewidth=2, label='时间最优路径', alpha=0.8)
            ax.scatter(x_coords[1:-1], y_coords[1:-1], color='green', s=30, alpha=0.6)

        # 添加图例
        ax.legend(loc='upper left', fontsize=9)

        # 添加标题
        ax.set_title('机器人避障路径规划 (O→A)', fontsize=14, fontweight='bold', pad=20)

        # 保存结果
        plt.tight_layout()
        plt.savefig('improved_path_planning.png', dpi=150, bbox_inches='tight')
        print("\n结果已保存到 'improved_path_planning.png'")

        # 显示结果
        plt.show()

        # 输出详细信息
        print("\n路径详细信息:")
        print("-" * 60)
        for i, segment in enumerate(result_distance['segment_info'], 1):
            if segment['type'] == 'line':
                print(f"段{i}: 直线段")
                print(f"  起点: ({segment['start'][0]:.1f}, {segment['start'][1]:.1f})")
                print(f"  终点: ({segment['end'][0]:.1f}, {segment['end'][1]:.1f})")
                print(f"  长度: {segment['length']:.2f}")
            else:
                print(f"段{i}: 圆弧")
                print(f"  起点: ({segment['start'][0]:.1f}, {segment['start'][1]:.1f})")
                print(f"  终点: ({segment['end'][0]:.1f}, {segment['end'][1]:.1f})")
                print(f"  圆心: ({segment['center'][0]:.1f}, {segment['center'][1]:.1f})")
                print(f"  半径: {segment['radius']:.2f}")
                print(f"  长度: {segment['length']:.2f}")
    else:
        print("未能找到有效路径！")


# 完整主程序
def full_main():
    """完整主程序"""
    print("=" * 60)
    print("机器人避障路径规划系统（完整版）")
    print("=" * 60)

    from map import plot_obstacles_with_points

    # 生成地图
    print("正在生成地图...")
    fig, ax, obstacles, key_points = plot_obstacles_with_points()

    # 关键点
    key_points = {
        'O': (0.0, 0.0),
        'A': (300.0, 300.0),
        'B': (100.0, 700.0),
        'C': (700.0, 640.0)
    }

    # 定义路径任务
    tasks = [
        ('O→A', key_points['O'], key_points['A']),
        ('O→B', key_points['O'], key_points['B']),
        ('O→C', key_points['O'], key_points['C']),
    ]

    # 存储所有结果
    results = {}

    # 对每个任务执行路径规划
    for task_name, start, goal in tasks:
        print(f"\n{'=' * 40}")
        print(f"规划路径: {task_name}")
        print(f"起点: {start}, 终点: {goal}")
        print(f"{'=' * 40}")

        # 创建规划器
        planner = PSOPathPlanner(
            obstacles=obstacles,
            start=start,
            goal=goal,
            max_iter=80,
            pop_size=40,
            min_turn_radius=15
        )

        # 1. 最短路径规划
        print("寻找最短路径...")
        result_distance = planner.optimize(mode='distance')

        if result_distance['total_length'] < float('inf'):
            print(f"最短路径长度: {result_distance['total_length']:.2f}")
            print(f"最短路径时间: {result_distance['total_time']:.2f}秒")
            results[f'{task_name}_distance'] = result_distance
        else:
            print("未能找到最短路径")

        # 2. 最短时间路径规划（仅对O→A）
        if task_name == 'O→A':
            print("\n寻找最短时间路径...")
            result_time = planner.optimize(mode='time')

            if result_time['total_length'] < float('inf'):
                print(f"最短时间路径长度: {result_time['total_length']:.2f}")
                print(f"最短时间路径时间: {result_time['total_time']:.2f}秒")
                results[f'{task_name}_time'] = result_time
            else:
                print("未能找到最短时间路径")

    # 绘制所有路径
    if results:
        print("\n绘制路径图...")

        # 颜色映射
        colors = {
            'O→A_distance': 'blue',
            'O→A_time': 'cyan',
            'O→B_distance': 'green',
            'O→C_distance': 'orange'
        }

        linestyles = {
            '_distance': '-',
            '_time': '--'
        }

        # 绘制路径
        for task_name, result in results.items():
            if '_distance' in task_name:
                color = colors.get(task_name, 'purple')
                linestyle = '-'
                label = task_name
            else:
                color = colors.get(task_name, 'red')
                linestyle = '--'
                label = task_name

            # 提取路径点
            path_points = result['path_points']
            x_coords = [p[0] for p in path_points]
            y_coords = [p[1] for p in path_points]

            ax.plot(x_coords, y_coords, color=color, linestyle=linestyle,
                    linewidth=2, alpha=0.8, label=label)

        # 添加图例
        ax.legend(loc='upper left', fontsize=9)
        ax.set_title('机器人避障路径规划结果', fontsize=14, fontweight='bold', pad=20)

        plt.tight_layout()
        plt.savefig('full_path_planning.png', dpi=150, bbox_inches='tight')
        print("结果已保存到 'full_path_planning.png'")

        # 保存详细结果
        with open('full_results.txt', 'w', encoding='utf-8') as f:
            for task_name, result in results.items():
                f.write(f"{'=' * 60}\n")
                f.write(f"路径: {task_name}\n")
                f.write(f"{'-' * 60}\n")
                f.write(f"总长度: {result['total_length']:.2f}\n")
                f.write(f"总时间: {result['total_time']:.2f}秒\n\n")

        print("详细结果已保存到 'full_results.txt'")

        plt.show()
    else:
        print("没有找到任何有效路径！")


if __name__ == "__main__":
    # 运行测试版本
    test_main()

    # 如果需要运行完整版本，取消下面的注释
    # full_main()