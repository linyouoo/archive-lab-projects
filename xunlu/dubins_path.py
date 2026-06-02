"""
Dubins路径生成器
生成直线-圆弧-直线路径（固定最小半径）
"""
import numpy as np
import math
from geometry_utils import normalize_angle, angle_between


class DubinsPath:
    """Dubins路径类"""

    def __init__(self, start, end, radius=10.0):
        """
        初始化Dubins路径
        start: (x, y, theta) 起点坐标和方向（弧度）
        end: (x, y, theta) 终点坐标和方向（弧度）
        radius: 转弯半径
        """
        self.start = start
        self.end = end
        self.radius = radius
        self.segments = []  # 路径段列表
        self.length = 0.0
        self._calculate_path()

    def _calculate_path(self):
        """计算Dubins路径"""
        x1, y1, theta1 = self.start
        x2, y2, theta2 = self.end

        # 简化为直接连接（实际应实现完整的Dubins路径算法）
        # 这里先实现一个简单的版本：直线或单圆弧

        # 计算起点到终点的向量
        dx = x2 - x1
        dy = y2 - y1
        dist = math.sqrt(dx ** 2 + dy ** 2)

        # 如果方向接近一致，用直线
        target_angle = math.atan2(dy, dx)
        angle_diff1 = normalize_angle(target_angle - theta1)
        angle_diff2 = normalize_angle(theta2 - target_angle)

        if abs(angle_diff1) < 0.1 and abs(angle_diff2) < 0.1:
            # 直线连接
            self.segments.append({
                'type': 'line',
                'start': (x1, y1),
                'end': (x2, y2),
                'length': dist
            })
            self.length = dist
        else:
            # 需要转弯：直线-圆弧-直线
            # 这里简化处理：使用一个圆弧
            # 实际Dubins路径有6种情况，这里先实现一种

            # 计算圆心
            # 简单方法：计算垂直平分线上的圆心
            mid_x = (x1 + x2) / 2
            mid_y = (y1 + y2) / 2

            # 计算起点和终点的方向向量
            v1 = (math.cos(theta1), math.sin(theta1))
            v2 = (math.cos(theta2), math.sin(theta2))

            # 计算圆心（简化，实际应解方程）
            # 这里用起点和终点到圆心的连线垂直方向向量
            center_x = x1 + self.radius * (-v1[1])  # 垂直方向
            center_y = y1 + self.radius * v1[0]

            # 计算圆弧角度
            angle1 = math.atan2(y1 - center_y, x1 - center_x)
            angle2 = math.atan2(y2 - center_y, x2 - center_x)

            # 确保角度差在正确方向
            angle_diff = normalize_angle(angle2 - angle1)

            self.segments.append({
                'type': 'arc',
                'start': (x1, y1),
                'end': (x2, y2),
                'center': (center_x, center_y),
                'radius': self.radius,
                'start_angle': angle1,
                'end_angle': angle2,
                'angle_diff': angle_diff,
                'length': abs(angle_diff) * self.radius
            })
            self.length = abs(angle_diff) * self.radius

    def get_points(self, num_points=100):
        """采样路径上的点"""
        points = []

        for segment in self.segments:
            if segment['type'] == 'line':
                x1, y1 = segment['start']
                x2, y2 = segment['end']
                for i in range(num_points // len(self.segments)):
                    t = i / (num_points // len(self.segments))
                    x = x1 + t * (x2 - x1)
                    y = y1 + t * (y2 - y1)
                    points.append((x, y))
            else:  # arc
                cx, cy = segment['center']
                r = segment['radius']
                start_angle = segment['start_angle']
                end_angle = segment['end_angle']
                angle_diff = segment['angle_diff']

                for i in range(num_points // len(self.segments)):
                    t = i / (num_points // len(self.segments))
                    angle = start_angle + t * angle_diff
                    x = cx + r * math.cos(angle)
                    y = cy + r * math.sin(angle)
                    points.append((x, y))

        return points


def dubins_shortest_path(start, end, radius):
    """
    计算Dubins最短路径
    返回：路径段列表
    """
    path = DubinsPath(start, end, radius)
    return path.segments


class DubinsState:
    """Dubins路径的状态表示"""

    def __init__(self, x, y, theta):
        self.x = x
        self.y = y
        self.theta = theta

    def __repr__(self):
        return f"({self.x:.1f}, {self.y:.1f}, {math.degrees(self.theta):.1f}°)"