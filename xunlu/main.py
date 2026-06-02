"""
主程序：计算所有要求的路径
"""
import math
import json
from map import create_obstacle_map, plot_obstacles_with_points
from path_planner import plan_path
from time_optimizer import TimeOptimalPlanner, path_time_cost


def extract_obstacle_info(obstacles):
    """从地图中提取障碍物信息"""
    obs_info = []

    for obs in obstacles:
        if obs['type'] == 'circle':
            obs_info.append({
                'type': 'circle',
                'center': obs['center'],
                'radius': obs['radius']
            })
        else:  # rectangle or polygon
            obs_info.append({
                'type': 'polygon',
                'vertices': obs['vertices']
            })

    return obs_info


def format_path_output(segments, total_length, total_time=None):
    """格式化路径输出"""
    output = []

    for i, seg in enumerate(segments):
        if seg['type'] == 'line':
            output.append({
                'segment_id': i+1,
                'type': '直线',
                'start': seg['start'],
                'end': seg['end'],
                'length': seg['length']
            })
        else:  # arc
            output.append({
                'segment_id': i+1,
                'type': '圆弧',
                'start': seg['start'],
                'end': seg['end'],
                'center': seg['center'],
                'radius': seg['radius'],
                'start_angle': seg.get('start_angle', 0),
                'end_angle': seg.get('end_angle', 0),
                'length': seg['length']
            })

    result = {
        'segments': output,
        'total_length': total_length
    }

    if total_time is not None:
        result['total_time'] = total_time

    return result


def save_results(results, filename):
    """保存结果到JSON文件"""
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"结果已保存到 {filename}")


def main():
    """主函数"""
    print("=" * 60)
    print("机器人避障路径规划")
    print("=" * 60)

    # 1. 创建地图和获取障碍物
    print("\n1. 加载地图和障碍物...")
    fig, ax, obstacles, key_points = plot_obstacles_with_points()
    obs_info = extract_obstacle_info(obstacles)

    # 地图边界
    bounds = (0, 800, 0, 800)

    # 关键点
    O = key_points['O']
    A = key_points['A']
    B = key_points['B']
    C = key_points['C']

    print(f"关键点坐标:")
    print(f"  O: {O}")
    print(f"  A: {A}")
    print(f"  B: {B}")
    print(f"  C: {C}")
    print(f"障碍物数量: {len(obs_info)}")

    # 存储所有结果
    all_results = {}

    # 2. O→A 最短路径
    print("\n2. 计算 O→A 最短路径...")
    path_segments, total_length, success = plan_path(O, A, obs_info, bounds)

    if success:
        total_time = path_time_cost(path_segments)
        all_results['O_to_A_shortest'] = format_path_output(
            path_segments, total_length, total_time
        )
        print(f"  路径长度: {total_length:.2f}")
        print(f"  路径时间: {total_time:.2f}秒")
    else:
        print("  未找到路径")

    # 3. O→B 最短路径
    print("\n3. 计算 O→B 最短路径...")
    path_segments, total_length, success = plan_path(O, B, obs_info, bounds)

    if success:
        total_time = path_time_cost(path_segments)
        all_results['O_to_B_shortest'] = format_path_output(
            path_segments, total_length, total_time
        )
        print(f"  路径长度: {total_length:.2f}")
        print(f"  路径时间: {total_time:.2f}秒")
    else:
        print("  未找到路径")

    # 4. O→C 最短路径
    print("\n4. 计算 O→C 最短路径...")
    path_segments, total_length, success = plan_path(O, C, obs_info, bounds)

    if success:
        total_time = path_time_cost(path_segments)
        all_results['O_to_C_shortest'] = format_path_output(
            path_segments, total_length, total_time
        )
        print(f"  路径长度: {total_length:.2f}")
        print(f"  路径时间: {total_time:.2f}秒")
    else:
        print("  未找到路径")

    # 5. O→A→B→C→O 最短路径
    print("\n5. 计算 O→A→B→C→O 最短路径...")
    # 分段计算
    segments_OA, length_OA, _ = plan_path(O, A, obs_info, bounds)
    segments_AB, length_AB, _ = plan_path(A, B, obs_info, bounds)
    segments_BC, length_BC, _ = plan_path(B, C, obs_info, bounds)
    segments_CO, length_CO, _ = plan_path(C, O, obs_info, bounds)

    # 合并所有段
    all_segments = []
    if segments_OA:
        all_segments.extend(segments_OA)
    if segments_AB:
        all_segments.extend(segments_AB)
    if segments_BC:
        all_segments.extend(segments_BC)
    if segments_CO:
        all_segments.extend(segments_CO)

    total_length = length_OA + length_AB + length_BC + length_CO
    total_time = path_time_cost(all_segments)

    all_results['O_to_A_to_B_to_C_to_O'] = format_path_output(
        all_segments, total_length, total_time
    )
    print(f"  总路径长度: {total_length:.2f}")
    print(f"  总路径时间: {total_time:.2f}秒")

    # 6. O→A 最短时间路径
    print("\n6. 计算 O→A 最短时间路径...")
    time_planner = TimeOptimalPlanner(O, A, obs_info, bounds)
    time_segments, opt_length, opt_time = time_planner.find_shortest_time_path()

    if time_segments:
        all_results['O_to_A_optimal_time'] = format_path_output(
            time_segments, opt_length, opt_time
        )
        print(f"  最优路径长度: {opt_length:.2f}")
        print(f"  最优路径时间: {opt_time:.2f}秒")
    else:
        print("  未找到最优时间路径")

    # 7. 保存结果
    print("\n7. 保存结果...")
    save_results(all_results, 'path_results.json')

    # 8. 打印详细结果
    print("\n" + "=" * 60)
    print("详细结果汇总:")
    print("=" * 60)

    for path_name, result in all_results.items():
        print(f"\n{path_name}:")
        print(f"  总距离: {result['total_length']:.2f}")
        if 'total_time' in result:
            print(f"  总时间: {result['total_time']:.2f}秒")

        print(f"  路径段数: {len(result['segments'])}")

        # 打印前几段详细信息
        for i, seg in enumerate(result['segments'][:3]):  # 只显示前3段
            if seg['type'] == '直线':
                print(f"    段{i+1}: {seg['type']}")
                print(f"      起点: {seg['start']}")
                print(f"      终点: {seg['end']}")
                print(f"      长度: {seg['length']:.2f}")
            else:
                print(f"    段{i+1}: {seg['type']}")
                print(f"      起点: {seg['start']}")
                print(f"      终点: {seg['end']}")
                print(f"      圆心: {seg['center']}")
                print(f"      半径: {seg['radius']:.2f}")
                print(f"      长度: {seg['length']:.2f}")

        if len(result['segments']) > 3:
            print(f"    ... 还有 {len(result['segments']) - 3} 段")

    print("\n" + "=" * 60)
    print("计算完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()