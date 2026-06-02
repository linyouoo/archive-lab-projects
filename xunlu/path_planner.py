"""
RRT*路径规划器
在障碍物环境中规划路径
"""
import numpy as np
import math
import random
from collections import defaultdict
import heapq
from geometry_utils import point_to_polygon_distance, circle_line_intersection
from dubins_path import DubinsPath, DubinsState


class RRTStarPlanner:
    """RRT*路径规划器"""

    def __init__(self, start, goal, obstacles, bounds,
                 min_radius=10.0, step_size=30.0, max_iter=5000):
        """
        初始化规划器
        start: (x, y, theta) 起点
        goal: (x, y, theta) 终点
        obstacles: 障碍物列表
        bounds: (xmin, xmax, ymin, ymax) 边界
        """
        self.start = DubinsState(*start)
        self.goal = DubinsState(*goal)
        self.obstacles = obstacles
        self.bounds = bounds
        self.min_radius = min_radius
        self.step_size = step_size
        self.max_iter = max_iter

        self.nodes = [self.start]
        self.parents = {0: -1}  # 节点索引到父节点索引的映射
        self.costs = {0: 0.0}   # 从起点到节点的代价

        # 为快速邻居搜索创建空间划分
        self.node_positions = [(self.start.x, self.start.y)]

    def random_state(self):
        """生成随机状态"""
        xmin, xmax, ymin, ymax = self.bounds
        x = random.uniform(xmin, xmax)
        y = random.uniform(ymin, ymax)
        theta = random.uniform(-math.pi, math.pi)
        return DubinsState(x, y, theta)

    def nearest_neighbor(self, state):
        """找到最近的节点"""
        min_dist = float('inf')
        nearest_idx = 0

        for i, node in enumerate(self.nodes):
            # 考虑位置和方向的距离
            pos_dist = math.sqrt((node.x - state.x)**2 + (node.y - state.y)**2)
            if pos_dist < min_dist:
                min_dist = pos_dist
                nearest_idx = i

        return nearest_idx

    def steer(self, from_state, to_state):
        """从from_state向to_state生长一步"""
        # 计算方向和距离
        dx = to_state.x - from_state.x
        dy = to_state.y - from_state.y
        dist = math.sqrt(dx**2 + dy**2)

        if dist < self.step_size:
            return to_state  # 已经在步长范围内

        # 按步长缩放
        ratio = self.step_size / dist
        new_x = from_state.x + dx * ratio
        new_y = from_state.y + dy * ratio

        # 保持原方向或计算新方向
        # 这里简化：方向指向目标
        new_theta = math.atan2(dy, dx)

        return DubinsState(new_x, new_y, new_theta)

    def check_collision(self, state1, state2):
        """检查两个状态之间的路径是否碰撞"""
        # 生成Dubins路径
        try:
            path = DubinsPath(
                (state1.x, state1.y, state1.theta),
                (state2.x, state2.y, state2.theta),
                self.min_radius
            )
        except:
            # 如果Dubins路径生成失败，假设碰撞
            return True

        # 采样路径点检查碰撞
        points = path.get_points(num_points=20)

        for point in points:
            x, y = point
            # 检查是否在边界内
            xmin, xmax, ymin, ymax = self.bounds
            if not (xmin <= x <= xmax and ymin <= y <= ymax):
                return True

            # 检查与障碍物的距离
            for obstacle in self.obstacles:
                if obstacle['type'] == 'circle':
                    cx, cy = obstacle['center']
                    r = obstacle['radius'] + 10  # 考虑安全距离
                    dist = math.sqrt((x - cx)**2 + (y - cy)**2)
                    if dist < r:
                        return True
                elif obstacle['type'] == 'polygon':
                    # 检查点到多边形的距离
                    dist = point_to_polygon_distance(point, obstacle['vertices'])
                    if dist < 10:  # 安全距离
                        return True

        return False

    def find_nearby_nodes(self, state, radius):
        """找到半径内的所有节点"""
        nearby = []
        for i, node in enumerate(self.nodes):
            dist = math.sqrt((node.x - state.x)**2 + (node.y - state.y)**2)
            if dist < radius:
                nearby.append(i)
        return nearby

    def calculate_path_cost(self, from_idx, to_state):
        """计算从节点到状态的路径代价（距离）"""
        from_state = self.nodes[from_idx]
        try:
            path = DubinsPath(
                (from_state.x, from_state.y, from_state.theta),
                (to_state.x, to_state.y, to_state.theta),
                self.min_radius
            )
            return path.length
        except:
            return float('inf')

    def plan(self):
        """执行RRT*规划"""
        goal_reached = False
        goal_idx = -1

        for iteration in range(self.max_iter):
            # 以一定概率采样目标点
            if random.random() < 0.1:
                rand_state = self.goal
            else:
                rand_state = self.random_state()

            # 找到最近节点
            nearest_idx = self.nearest_neighbor(rand_state)
            nearest_state = self.nodes[nearest_idx]

            # 向随机状态生长
            new_state = self.steer(nearest_state, rand_state)

            # 检查碰撞
            if self.check_collision(nearest_state, new_state):
                continue

            # 添加到树中
            new_idx = len(self.nodes)
            self.nodes.append(new_state)
            self.node_positions.append((new_state.x, new_state.y))

            # 确保costs字典中有新节点的条目
            self.costs[new_idx] = float('inf')

            # 寻找新节点的最佳父节点（重连）
            min_cost = self.costs[nearest_idx] + self.calculate_path_cost(nearest_idx, new_state)
            best_parent = nearest_idx

            # 寻找附近节点
            radius = min(self.step_size * 2, 100.0)
            nearby_indices = self.find_nearby_nodes(new_state, radius)

            for near_idx in nearby_indices:
                if near_idx == nearest_idx:
                    continue

                # 确保near_idx在costs中
                if near_idx not in self.costs:
                    self.costs[near_idx] = float('inf')

                # 检查是否可以通过near_idx以更小代价到达new_state
                if self.check_collision(self.nodes[near_idx], new_state):
                    continue

                cost = self.costs[near_idx] + self.calculate_path_cost(near_idx, new_state)
                if cost < min_cost:
                    min_cost = cost
                    best_parent = near_idx

            # 设置父节点和代价
            self.parents[new_idx] = best_parent
            self.costs[new_idx] = min_cost

            # 重连：尝试通过新节点改进附近节点的路径
            for near_idx in nearby_indices:
                if near_idx == best_parent:
                    continue

                # 确保near_idx在costs中
                if near_idx not in self.costs:
                    self.costs[near_idx] = float('inf')

                # 检查是否可以通过new_state以更小代价到达near_idx
                if self.check_collision(new_state, self.nodes[near_idx]):
                    continue

                new_cost = self.costs[new_idx] + self.calculate_path_cost(new_idx, self.nodes[near_idx])
                if new_cost < self.costs[near_idx]:
                    self.parents[near_idx] = new_idx
                    self.costs[near_idx] = new_cost

            # 检查是否到达目标
            dist_to_goal = math.sqrt(
                (new_state.x - self.goal.x)**2 + (new_state.y - self.goal.y)**2
            )
            if dist_to_goal < 20 and not goal_reached:
                # 尝试直接连接到目标
                if not self.check_collision(new_state, self.goal):
                    goal_idx = len(self.nodes)
                    self.nodes.append(self.goal)
                    self.parents[goal_idx] = new_idx
                    self.costs[goal_idx] = self.costs[new_idx] + self.calculate_path_cost(new_idx, self.goal)
                    goal_reached = True
                    print(f"到达目标! 迭代次数: {iteration}")
                    break

        if not goal_reached:
            # 找到离目标最近的节点
            min_dist = float('inf')
            for i, node in enumerate(self.nodes):
                dist = math.sqrt((node.x - self.goal.x)**2 + (node.y - self.goal.y)**2)
                if dist < min_dist:
                    min_dist = dist
                    goal_idx = i

            print(f"未直接到达目标，使用最近节点，距离: {min_dist:.2f}")

        # 提取路径
        path_indices = []
        current = goal_idx
        while current != -1:
            path_indices.append(current)
            current = self.parents.get(current, -1)

        path_indices.reverse()

        # 重建路径段
        path_segments = []
        total_length = 0.0

        for i in range(len(path_indices) - 1):
            from_idx = path_indices[i]
            to_idx = path_indices[i+1]

            from_state = self.nodes[from_idx]
            to_state = self.nodes[to_idx]

            # 生成Dubins路径段
            try:
                dubins_path = DubinsPath(
                    (from_state.x, from_state.y, from_state.theta),
                    (to_state.x, to_state.y, to_state.theta),
                    self.min_radius
                )

                # 添加所有段
                for segment in dubins_path.segments:
                    path_segments.append(segment)
                    total_length += segment['length']
            except:
                # 如果生成失败，跳过这个段
                continue

        return path_segments, total_length, goal_reached


def plan_path(start_pos, goal_pos, obstacles, bounds):
    """
    规划从起点到终点的路径
    返回：路径段列表，总长度
    """
    # 设置起点和终点的方向（朝向对方）
    dx = goal_pos[0] - start_pos[0]
    dy = goal_pos[1] - start_pos[1]

    # 如果起点和终点非常接近，使用默认方向
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        start_angle = 0
        goal_angle = 0
    else:
        start_angle = math.atan2(dy, dx)
        goal_angle = math.atan2(dy, dx)

    start_state = (start_pos[0], start_pos[1], start_angle)
    goal_state = (goal_pos[0], goal_pos[1], goal_angle)

    # 简化的障碍物表示
    simplified_obstacles = []
    for obs in obstacles:
        if obs['type'] == 'circle':
            simplified_obstacles.append({
                'type': 'circle',
                'center': obs['center'],
                'radius': obs['radius']
            })
        else:
            # 对于多边形，创建一个简化的碰撞检测
            simplified_obstacles.append({
                'type': 'polygon',
                'vertices': obs['vertices']
            })

    planner = RRTStarPlanner(
        start=start_state,
        goal=goal_state,
        obstacles=simplified_obstacles,
        bounds=bounds,
        min_radius=10.0,
        step_size=40.0,  # 增大步长
        max_iter=1000    # 减少迭代次数以加快速度
    )

    return planner.plan()