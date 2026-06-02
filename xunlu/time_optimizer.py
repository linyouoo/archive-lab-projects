"""
时间最优路径优化器
优化转弯半径以减少总时间
"""
import numpy as np
import math
from scipy.optimize import minimize


def turning_speed(radius):
    """
    转弯速度函数
    v(ρ) = 5 / (1 + e^(10 - 0.1ρ))
    """
    return 5.0 / (1.0 + math.exp(10.0 - 0.1 * radius))


def path_time_cost(path_segments):
    """
    计算路径的总时间
    假设直线段速度 = 5，圆弧段速度 = turning_speed(radius)
    """
    total_time = 0.0

    for segment in path_segments:
        if segment['type'] == 'line':
            # 直线段：速度固定为5
            time = segment['length'] / 5.0
        else:  # arc
            # 圆弧段：速度取决于半径
            radius = segment['radius']
            speed = turning_speed(radius)
            if speed <= 0:
                speed = 0.001  # 避免除零
            time = segment['length'] / speed

        total_time += time

    return total_time


def optimize_radius_for_time(path_segments):
    """
    优化路径中圆弧段的半径以减少总时间
    返回：优化后的路径段
    """
    # 找出所有圆弧段
    arc_segments = [i for i, seg in enumerate(path_segments) if seg['type'] == 'arc']

    if not arc_segments:
        return path_segments  # 没有圆弧，无需优化

    # 提取当前半径
    initial_radii = [path_segments[i]['radius'] for i in arc_segments]

    # 优化函数
    def objective(radii):
        # 创建路径副本
        modified_segments = path_segments.copy()

        # 更新半径
        for idx, radius in zip(arc_segments, radii):
            segment = modified_segments[idx].copy()

            # 确保半径不小于最小值
            radius = max(10.0, radius)

            # 更新半径和长度
            if 'angle_diff' in segment:
                segment['radius'] = radius
                segment['length'] = abs(segment['angle_diff']) * radius

            modified_segments[idx] = segment

        # 计算总时间
        return path_time_cost(modified_segments)

    # 约束：半径 ≥ 10
    bounds = [(10.0, 100.0) for _ in arc_segments]  # 上限设为100

    # 优化
    result = minimize(
        objective,
        initial_radii,
        bounds=bounds,
        method='L-BFGS-B',
        options={'maxiter': 100, 'ftol': 1e-6}
    )

    # 应用优化后的半径
    optimized_segments = path_segments.copy()

    for idx, radius in zip(arc_segments, result.x):
        segment = optimized_segments[idx].copy()
        radius = max(10.0, radius)

        # 更新半径和长度
        if 'angle_diff' in segment:
            segment['radius'] = radius
            segment['length'] = abs(segment['angle_diff']) * radius

        optimized_segments[idx] = segment

    return optimized_segments


class TimeOptimalPlanner:
    """时间最优路径规划器"""

    def __init__(self, start_pos, goal_pos, obstacles, bounds):
        self.start_pos = start_pos
        self.goal_pos = goal_pos
        self.obstacles = obstacles
        self.bounds = bounds

    def find_shortest_time_path(self):
        """
        寻找最短时间路径
        策略：先生成最短路径，然后优化半径
        """
        from path_planner import plan_path

        # 1. 先生成最短路径（使用最小半径10）
        print("正在生成最短路径...")
        path_segments, total_length, success = plan_path(
            self.start_pos, self.goal_pos, self.obstacles, self.bounds
        )

        if not success:
            print("警告：未找到有效路径")
            return None, None, None

        print(f"最短路径长度: {total_length:.2f}")
        print(f"最短路径时间: {path_time_cost(path_segments):.2f}秒")

        # 2. 优化圆弧半径以减少时间
        print("正在优化转弯半径以减少时间...")
        optimized_segments = optimize_radius_for_time(path_segments)

        # 计算优化后的总长度和时间
        opt_total_length = sum(seg['length'] for seg in optimized_segments)
        opt_total_time = path_time_cost(optimized_segments)

        print(f"优化后路径长度: {opt_total_length:.2f}")
        print(f"优化后路径时间: {opt_total_time:.2f}秒")

        return optimized_segments, opt_total_length, opt_total_time