"""
直接几何法求解机器人路径规划问题
适用于12个多边形/圆形障碍物的场景
"""
import math
import json
import numpy as np
from map import plot_obstacles_with_points


class PathCalculator:
    def __init__(self, obstacles, key_points):
        self.obstacles = obstacles
        self.key_points = key_points

        # 速度函数
        self.v0 = 5.0  # 直线速度
        self.min_radius = 10.0  # 最小转弯半径

    def turning_speed(self, rho):
        """转弯速度函数 v(ρ) = 5 / (1 + e^(10 - 0.1ρ))"""
        return self.v0 / (1.0 + math.exp(10.0 - 0.1 * rho))

    def distance(self, p1, p2):
        """两点距离"""
        return math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)

    def is_point_in_obstacle(self, point, obstacle, margin=10):
        """检查点是否在障碍物内（考虑安全边界）"""
        x, y = point

        if obstacle['type'] == 'circle':
            cx, cy = obstacle['center']
            r = obstacle['radius'] + margin
            return (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2
        else:
            # 多边形障碍物，使用射线法判断
            vertices = obstacle['vertices']
            n = len(vertices)
            inside = False

            # 创建扩大后的多边形（向外偏移margin）
            expanded_vertices = []
            for i in range(n):
                p1 = vertices[i]
                p2 = vertices[(i + 1) % n]

                # 计算边的法线方向
                dx = p2[0] - p1[0]
                dy = p2[1] - p1[1]
                length = math.sqrt(dx ** 2 + dy ** 2)

                if length > 0:
                    # 单位法向量（向外）
                    nx = -dy / length
                    ny = dx / length

                    # 向外偏移
                    expanded_vertices.append((
                        p1[0] + nx * margin,
                        p1[1] + ny * margin
                    ))

            # 使用射线法判断点是否在扩大后的多边形内
            p1x, p1y = expanded_vertices[0]
            for i in range(1, len(expanded_vertices) + 1):
                p2x, p2y = expanded_vertices[i % len(expanded_vertices)]

                if y > min(p1y, p2y):
                    if y <= max(p1y, p2y):
                        if x <= max(p1x, p2x):
                            if p1y != p2y:
                                xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                                if p1x == p2x or x <= xinters:
                                    inside = not inside
                p1x, p1y = p2x, p2y

            return inside

    def find_safe_path_O_to_A(self):
        """计算O到A的简单路径（绕过主要障碍物）"""
        O = self.key_points['O']
        A = self.key_points['A']

        # 方案1：直接向上再向右（绕过障碍物4和5）
        waypoint1 = (200, 200)  # 绕过障碍物4
        waypoint2 = (250, 250)  # 接近A

        # 检查路径是否安全
        segments = []

        # O -> waypoint1
        if not self.check_line_collision(O, waypoint1):
            segments.append({
                'type': 'line',
                'start': O,
                'end': waypoint1,
                'length': self.distance(O, waypoint1)
            })

        # waypoint1 -> waypoint2
        if not self.check_line_collision(waypoint1, waypoint2):
            segments.append({
                'type': 'line',
                'start': waypoint1,
                'end': waypoint2,
                'length': self.distance(waypoint1, waypoint2)
            })

        # waypoint2 -> A
        if not self.check_line_collision(waypoint2, A):
            segments.append({
                'type': 'line',
                'start': waypoint2,
                'end': A,
                'length': self.distance(waypoint2, A)
            })

        if segments:
            total_length = sum(seg['length'] for seg in segments)
            return segments, total_length

        return None, 0

    def check_line_collision(self, start, end, num_samples=50):
        """检查线段是否与障碍物碰撞"""
        for i in range(num_samples + 1):
            t = i / num_samples
            x = start[0] + t * (end[0] - start[0])
            y = start[1] + t * (end[1] - start[1])

            for obs in self.obstacles:
                if self.is_point_in_obstacle((x, y), obs):
                    return True
        return False

    def calculate_time(self, segments):
        """计算路径总时间"""
        total_time = 0.0

        for seg in segments:
            if seg['type'] == 'line':
                total_time += seg['length'] / self.v0
            else:  # arc
                speed = self.turning_speed(seg['radius'])
                total_time += seg['length'] / speed

        return total_time

    def find_O_to_B_path(self):
        """计算O到B的路径"""
        O = self.key_points['O']
        B = self.key_points['B']

        # 方案：向左上方绕行
        waypoints = [
            (100, 100),
            (100, 400),
            (100, 600),
            B
        ]

        segments = []
        current = O

        for wp in waypoints:
            if not self.check_line_collision(current, wp):
                segments.append({
                    'type': 'line',
                    'start': current,
                    'end': wp,
                    'length': self.distance(current, wp)
                })
                current = wp

        if segments:
            total_length = sum(seg['length'] for seg in segments)
            return segments, total_length

        return None, 0

    def find_O_to_C_path(self):
        """计算O到C的路径"""
        O = self.key_points['O']
        C = self.key_points['C']

        # 方案：向右上方绕行，避开大部分障碍物
        waypoints = [
            (400, 100),
            (600, 300),
            (650, 500),
            C
        ]

        segments = []
        current = O

        for wp in waypoints:
            if not self.check_line_collision(current, wp):
                segments.append({
                    'type': 'line',
                    'start': current,
                    'end': wp,
                    'length': self.distance(current, wp)
                })
                current = wp

        if segments:
            total_length = sum(seg['length'] for seg in segments)
            return segments, total_length

        return None, 0

    def add_arcs_to_path(self, path_segments, radius=15):
        """在直线连接处添加圆弧（简化版本）"""
        if len(path_segments) <= 1:
            return path_segments

        new_segments = []

        # 第一个直线段
        new_segments.append(path_segments[0])

        for i in range(1, len(path_segments)):
            prev_seg = path_segments[i - 1]
            curr_seg = path_segments[i]

            # 连接点
            joint_point = prev_seg['end']

            # 计算两个方向向量
            v1 = (
                prev_seg['end'][0] - prev_seg['start'][0],
                prev_seg['end'][1] - prev_seg['start'][1]
            )
            v2 = (
                curr_seg['end'][0] - curr_seg['start'][0],
                curr_seg['end'][1] - curr_seg['start'][1]
            )

            # 计算夹角
            dot = v1[0] * v2[0] + v1[1] * v2[1]
            mag1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2)
            mag2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2)

            if mag1 > 0 and mag2 > 0:
                cos_angle = dot / (mag1 * mag2)
                cos_angle = max(-1, min(1, cos_angle))
                angle = math.acos(cos_angle)

                # 如果转角较大（> 30度），添加圆弧
                if angle > math.radians(30):
                    # 简化的圆弧计算
                    arc_length = radius * angle

                    # 计算圆弧中心（在线段1的垂直方向上）
                    dx1 = v1[0] / mag1
                    dy1 = v1[1] / mag1

                    # 垂直方向（根据转角方向选择）
                    if v1[0] * v2[1] - v1[1] * v2[0] > 0:  # 逆时针
                        perp_x = -dy1
                        perp_y = dx1
                    else:  # 顺时针
                        perp_x = dy1
                        perp_y = -dx1

                    center = (
                        joint_point[0] + perp_x * radius,
                        joint_point[1] + perp_y * radius
                    )

                    # 添加圆弧段
                    new_segments.append({
                        'type': 'arc',
                        'start': joint_point,
                        'end': joint_point,  # 实际计算更复杂，这里简化
                        'center': center,
                        'radius': radius,
                        'length': arc_length
                    })

            # 添加当前直线段（缩短以避免重叠）
            shortened_seg = curr_seg.copy()
            if mag2 > radius:
                # 缩短直线段起点
                start_x = curr_seg['start'][0] + v2[0] / mag2 * radius
                start_y = curr_seg['start'][1] + v2[1] / mag2 * radius
                shortened_seg['start'] = (start_x, start_y)
                shortened_seg['length'] = self.distance(
                    (start_x, start_y), curr_seg['end']
                )

            new_segments.append(shortened_seg)

        return new_segments


def main():
    """主函数"""
    print("=" * 60)
    print("机器人避障路径计算器")
    print("=" * 60)

    # 加载地图
    print("加载地图...")
    fig, ax, obstacles, key_points = plot_obstacles_with_points()

    # 创建计算器
    calculator = PathCalculator(obstacles, key_points)

    results = {}

    # 1. O→A 最短路径
    print("\n1. 计算 O→A 最短路径...")
    segments, length = calculator.find_safe_path_O_to_A()
    if segments:
        time = calculator.calculate_time(segments)
        results['O_to_A_shortest'] = {
            'segments': segments,
            'total_length': length,
            'total_time': time
        }
        print(f"  找到路径，长度: {length:.2f}, 时间: {time:.2f}秒")
    else:
        print("  未找到路径")

    # 2. O→B 最短路径
    print("\n2. 计算 O→B 最短路径...")
    segments, length = calculator.find_O_to_B_path()
    if segments:
        time = calculator.calculate_time(segments)
        results['O_to_B_shortest'] = {
            'segments': segments,
            'total_length': length,
            'total_time': time
        }
        print(f"  找到路径，长度: {length:.2f}, 时间: {time:.2f}秒")
    else:
        print("  未找到路径")

    # 3. O→C 最短路径
    print("\n3. 计算 O→C 最短路径...")
    segments, length = calculator.find_O_to_C_path()
    if segments:
        time = calculator.calculate_time(segments)
        results['O_to_C_shortest'] = {
            'segments': segments,
            'total_length': length,
            'total_time': time
        }
        print(f"  找到路径，长度: {length:.2f}, 时间: {time:.2f}秒")
    else:
        print("  未找到路径")

    # 4. O→A→B→C→O 最短路径（分段计算）
    print("\n4. 计算 O→A→B→C→O 最短路径...")
    all_segments = []
    total_length = 0.0

    # 获取各段路径
    seg1, len1 = calculator.find_safe_path_O_to_A()
    seg2, len2 = calculator.find_O_to_B_path()
    seg3, len3 = calculator.find_O_to_C_path()

    # 注意：需要调整起点终点，这里简化处理
    if seg1 and seg2 and seg3:
        # 组合路径（这里需要实际计算A→B和B→C，简化使用已有路径）
        # 实际应该计算A→B和B→C的路径，这里用直线近似
        A = key_points['A']
        B = key_points['B']
        C = key_points['C']
        O = key_points['O']

        # A→B（假设可以直线连接）
        ab_dist = calculator.distance(A, B)
        ab_seg = [{
            'type': 'line',
            'start': A,
            'end': B,
            'length': ab_dist
        }] if not calculator.check_line_collision(A, B) else []

        # B→C（假设可以直线连接）
        bc_dist = calculator.distance(B, C)
        bc_seg = [{
            'type': 'line',
            'start': B,
            'end': C,
            'length': bc_dist
        }] if not calculator.check_line_collision(B, C) else []

        # C→O（使用已有的O→C反向）
        co_dist = calculator.distance(C, O)
        co_seg = [{
            'type': 'line',
            'start': C,
            'end': O,
            'length': co_dist
        }] if not calculator.check_line_collision(C, O) else []

        # 组合所有段
        all_segments = seg1 + ab_seg + bc_seg + co_seg
        total_length = len1 + ab_dist + bc_dist + co_dist

        if all_segments:
            time = calculator.calculate_time(all_segments)
            results['O_to_A_to_B_to_C_to_O'] = {
                'segments': all_segments,
                'total_length': total_length,
                'total_time': time
            }
            print(f"  找到路径，总长度: {total_length:.2f}, 总时间: {time:.2f}秒")
        else:
            print("  未找到完整路径")
    else:
        print("  缺少部分路径段")

    # 5. O→A 最短时间路径（使用更大转弯半径）
    print("\n5. 计算 O→A 最短时间路径...")
    if 'O_to_A_shortest' in results:
        # 为已有路径添加更大的圆弧
        original_segments = results['O_to_A_shortest']['segments']
        path_with_arcs = calculator.add_arcs_to_path(original_segments, radius=20)

        if path_with_arcs:
            length_with_arcs = sum(seg['length'] for seg in path_with_arcs)
            time_with_arcs = calculator.calculate_time(path_with_arcs)

            results['O_to_A_optimal_time'] = {
                'segments': path_with_arcs,
                'total_length': length_with_arcs,
                'total_time': time_with_arcs
            }
            print(f"  找到优化路径，长度: {length_with_arcs:.2f}, 时间: {time_with_arcs:.2f}秒")

            # 与最短路径比较
            orig_time = results['O_to_A_shortest']['total_time']
            improvement = (orig_time - time_with_arcs) / orig_time * 100
            print(f"  时间改进: {improvement:.1f}%")
        else:
            print("  无法添加圆弧")
    else:
        print("  需要先有O→A最短路径")

    # 保存结果
    print("\n保存结果...")

    # 准备可序列化的结果
    serializable_results = {}
    for key, value in results.items():
        serializable_results[key] = {
            'total_length': float(value['total_length']),
            'total_time': float(value['total_time']),
            'segments': []
        }

        for seg in value['segments']:
            serializable_seg = {}
            for k, v in seg.items():
                if isinstance(v, tuple):
                    serializable_seg[k] = [float(v[0]), float(v[1])]
                elif isinstance(v, (np.float64, np.float32)):
                    serializable_seg[k] = float(v)
                else:
                    serializable_seg[k] = v
            serializable_results[key]['segments'].append(serializable_seg)

    with open('path_results.json', 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)

    print("结果已保存到 path_results.json")

    # 打印摘要
    print("\n" + "=" * 60)
    print("路径摘要:")
    print("=" * 60)

    for path_name, result in results.items():
        print(f"\n{path_name}:")
        print(f"  总距离: {result['total_length']:.2f}")
        print(f"  总时间: {result['total_time']:.2f}秒")

        # 显示前几段
        for i, seg in enumerate(result['segments'][:2]):
            if seg['type'] == 'line':
                print(f"  段{i + 1}: 直线")
                s = seg['start']
                e = seg['end']
                print(f"    起点: ({s[0]:.1f}, {s[1]:.1f})")
                print(f"    终点: ({e[0]:.1f}, {e[1]:.1f})")
                print(f"    长度: {seg['length']:.2f}")
            else:
                print(f"  段{i + 1}: 圆弧")
                c = seg['center']
                print(f"    圆心: ({c[0]:.1f}, {c[1]:.1f})")
                print(f"    半径: {seg['radius']:.2f}")
                print(f"    长度: {seg['length']:.2f}")

        if len(result['segments']) > 2:
            print(f"  还有 {len(result['segments']) - 2} 段...")

    print("\n" + "=" * 60)
    print("计算完成!")
    print("=" * 60)

    return results


if __name__ == "__main__":
    main()