"""
几何计算工具函数
处理多边形膨胀、距离计算、碰撞检测等
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
from shapely.geometry import Point, Polygon as ShapelyPolygon, LineString
from shapely.geometry import box as ShapelyBox
import math


def expand_polygon(vertices, distance):
    """
    多边形向外膨胀固定距离
    vertices: 多边形顶点列表 [(x1,y1), (x2,y2), ...]
    distance: 膨胀距离
    返回: 膨胀后的多边形顶点
    """
    if len(vertices) < 3:
        return vertices

    expanded_vertices = []
    n = len(vertices)

    for i in range(n):
        # 当前点
        p1 = np.array(vertices[i])
        # 前一个点
        p0 = np.array(vertices[(i - 1) % n])
        # 后一个点
        p2 = np.array(vertices[(i + 1) % n])

        # 计算两条边的单位向量
        v1 = p1 - p0
        v2 = p2 - p1
        v1_norm = np.linalg.norm(v1)
        v2_norm = np.linalg.norm(v2)

        if v1_norm == 0 or v2_norm == 0:
            expanded_vertices.append(p1)
            continue

        v1_unit = v1 / v1_norm
        v2_unit = v2 / v2_norm

        # 计算角平分线方向
        # 对于凸多边形，向外膨胀是v1_unit旋转90度 + v2_unit旋转90度的平均值
        v1_normal = np.array([-v1_unit[1], v1_unit[0]])
        v2_normal = np.array([-v2_unit[1], v2_unit[0]])

        # 确保法线向外
        # 简单方法：取两个法线的平均值
        normal = (v1_normal + v2_normal) / 2
        normal_norm = np.linalg.norm(normal)
        if normal_norm > 0:
            normal = normal / normal_norm

        # 膨胀点
        expanded_point = p1 + normal * distance
        expanded_vertices.append(expanded_point)

    return expanded_vertices


def point_to_line_distance(point, line_start, line_end):
    """
    计算点到线段的最近距离
    """
    px, py = point
    x1, y1 = line_start
    x2, y2 = line_end

    line_vec = np.array([x2 - x1, y2 - y1])
    point_vec = np.array([px - x1, py - y1])

    line_len = np.linalg.norm(line_vec)
    if line_len == 0:
        return np.linalg.norm(point_vec)

    line_unit = line_vec / line_len

    # 投影长度
    projection = np.dot(point_vec, line_unit)

    if projection < 0:
        # 最近点是起点
        closest = np.array([x1, y1])
    elif projection > line_len:
        # 最近点是终点
        closest = np.array([x2, y2])
    else:
        # 在线段上
        closest = np.array([x1, y1]) + projection * line_unit

    return np.linalg.norm(np.array([px, py]) - closest)


def point_to_polygon_distance(point, polygon_vertices):
    """
    计算点到多边形的最短距离（到边）
    """
    min_dist = float('inf')
    n = len(polygon_vertices)

    for i in range(n):
        start = polygon_vertices[i]
        end = polygon_vertices[(i + 1) % n]
        dist = point_to_line_distance(point, start, end)
        min_dist = min(min_dist, dist)

    return min_dist


def circle_line_intersection(circle_center, radius, line_start, line_end):
    """
    计算线段与圆的交点
    返回交点列表（最多2个）
    """
    cx, cy = circle_center
    x1, y1 = line_start
    x2, y2 = line_end

    # 线段方向向量
    dx = x2 - x1
    dy = y2 - y1

    # 线段参数方程: x = x1 + t*dx, y = y1 + t*dy, 0 <= t <= 1
    # 代入圆方程 (x-cx)^2 + (y-cy)^2 = r^2

    # 二次方程系数
    A = dx ** 2 + dy ** 2
    B = 2 * (dx * (x1 - cx) + dy * (y1 - cy))
    C = (x1 - cx) ** 2 + (y1 - cy) ** 2 - radius ** 2

    discriminant = B ** 2 - 4 * A * C

    if discriminant < 0:
        return []  # 没有交点

    sqrt_disc = math.sqrt(discriminant)
    t1 = (-B + sqrt_disc) / (2 * A)
    t2 = (-B - sqrt_disc) / (2 * A)

    intersections = []
    for t in [t1, t2]:
        if 0 <= t <= 1:
            x = x1 + t * dx
            y = y1 + t * dy
            intersections.append((x, y))

    return intersections


def normalize_angle(angle):
    """将角度归一化到 [-π, π]"""
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle


def angle_between(v1, v2):
    """计算两个向量之间的夹角（带方向）"""
    cross = v1[0] * v2[1] - v1[1] * v2[0]  # 叉积确定方向
    dot = v1[0] * v2[0] + v1[1] * v2[1]  # 点积
    angle = math.atan2(cross, dot)
    return angle


def create_shapely_polygon(vertices):
    """创建Shapely多边形对象"""
    return ShapelyPolygon(vertices)


def create_shapely_circle(center, radius, n_segments=32):
    """创建Shapely圆形对象（近似为多边形）"""
    points = []
    for i in range(n_segments):
        angle = 2 * math.pi * i / n_segments
        x = center[0] + radius * math.cos(angle)
        y = center[1] + radius * math.sin(angle)
        points.append((x, y))
    return ShapelyPolygon(points)


def line_circle_tangent_points(circle_center, radius, external_point, right_tangent=True):
    """
    计算从外部点到圆的切线切点
    right_tangent: True为右切线，False为左切线
    """
    cx, cy = circle_center
    px, py = external_point

    # 点到圆心的向量
    dx = cx - px
    dy = cy - py
    d = math.sqrt(dx ** 2 + dy ** 2)

    if d <= radius:
        return None  # 点在圆内或圆上，没有切线

    # 角度计算
    alpha = math.atan2(dy, dx)
    beta = math.asin(radius / d)

    if right_tangent:
        angle = alpha - beta
    else:
        angle = alpha + beta

    # 切点坐标
    tx = cx - radius * math.cos(angle)
    ty = cy - radius * math.sin(angle)

    return (tx, ty)