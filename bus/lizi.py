import numpy as np
import random
import pandas as pd


# 读取公交数据 - 修改为读取合并数据格式
def load_bus_data():
    # 读取Excel文件
    df = pd.read_excel('公交上下行合并数据.xlsx', sheet_name='Sheet1')

    # 初始化数据结构
    up_data = {}
    down_data = {}

    # 时段列表
    time_slots = [f"{5 + i}:00-{6 + i}:00" for i in range(18)]

    # 处理上行数据 (A13→A0)
    up_df = df[df['方向名称'] == '上行']

    for time_key in time_slots:
        time_df = up_df[up_df['时间组'] == time_key]

        # 提取上车人数 (A13到A0站)
        up_values = []
        down_values = []

        # 站点顺序: A13, A12, A11, A10, A9, A8, A7, A6, A5, A4, A3, A2, A1, A0
        stations_up = ['A13', 'A12', 'A11', 'A10', 'A9', 'A8', 'A7', 'A6', 'A5', 'A4', 'A3', 'A2', 'A1', 'A0']

        for station in stations_up:
            station_up = time_df[(time_df['站点名称'] == station) & (time_df['上下车类型'] == '上')]
            station_down = time_df[(time_df['站点名称'] == station) & (time_df['上下车类型'] == '下')]

            up_count = station_up['人数'].sum() if not station_up.empty else 0
            down_count = station_down['人数'].sum() if not station_down.empty else 0

            up_values.append(up_count)
            down_values.append(down_count)

        up_data[time_key] = {
            'up': np.array(up_values, dtype=float),
            'down': np.array(down_values, dtype=float)
        }

    # 处理下行数据 (A0→A13)
    down_df = df[df['方向名称'] == '下行']

    for time_key in time_slots:
        time_df = down_df[down_df['时间组'] == time_key]

        # 提取上车人数 (A0到A13站)
        up_values = []
        down_values = []

        # 站点顺序: A0, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13
        stations_down = ['A0', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7', 'A8', 'A9', 'A10', 'A11', 'A12', 'A13']

        for station in stations_down:
            station_up = time_df[(time_df['站点名称'] == station) & (time_df['上下车类型'] == '上')]
            station_down = time_df[(time_df['站点名称'] == station) & (time_df['上下车类型'] == '下')]

            up_count = station_up['人数'].sum() if not station_up.empty else 0
            down_count = station_down['人数'].sum() if not station_down.empty else 0

            up_values.append(up_count)
            down_values.append(down_count)

        down_data[time_key] = {
            'up': np.array(up_values, dtype=float),
            'down': np.array(down_values, dtype=float)
        }

    return up_data, down_data


# 加载数据
UP_DATA, DOWN_DATA = load_bus_data()

# 初始化参数
POP_SIZE = 50  # 粒子群规模
GEN_MAX = 100  # 最大迭代次数
C1 = 2.0  # 个体学习因子
C2 = 2.0  # 社会学习因子
W_MAX = 0.9  # 最大惯性权重
W_MIN = 0.4  # 最小惯性权重
ALPHA = 0.4  # 候车时间权重
BETA = 0.3  # 车辆数权重
GAMMA = 0.3  # 空载/超员权重

# 时段划分（18个时段：5:00-23:00，每小时1个）
TIME_SLOTS = 18
# 各时段发车间隔范围（分钟）
INTERVAL_RANGE = [(5, 10), (5, 10), (3, 5), (3, 6), (6, 8), (6, 8),
                  (6, 8), (6, 8), (6, 8), (6, 8), (6, 8), (6, 8),
                  (4, 6), (3, 5), (4, 6), (6, 8), (8, 10), (8, 10)]


# 计算各时段乘客需求
def calculate_passenger_demand():
    demand = []
    time_labels = [f"{5 + i}:00-{6 + i}:00" for i in range(TIME_SLOTS)]

    for time_key in time_labels:
        # 计算该时段总乘客需求（上行+下行）
        up_total = np.sum(UP_DATA[time_key]['up']) + np.sum(UP_DATA[time_key]['down'])
        down_total = np.sum(DOWN_DATA[time_key]['up']) + np.sum(DOWN_DATA[time_key]['down'])
        total_demand = up_total + down_total
        demand.append(total_demand)

    # 归一化到0-1范围
    max_demand = max(demand)
    normalized_demand = [d / max_demand for d in demand]

    return normalized_demand


# 计算乘客需求
PASSENGER_DEMAND = calculate_passenger_demand()


# 目标函数（计算目标函数值，值越小越优）
def objective_function(individual):
    total_wait_time = 0
    total_vehicles = 0
    total_over_empty = 0

    for i in range(TIME_SLOTS):
        interval = individual[i]
        demand = PASSENGER_DEMAND[i]

        # 候车时间 = 发车间隔 / 2
        wait_time = interval / 2
        total_wait_time += wait_time

        # 车辆数 = 线路单程时间 / 发车间隔 (假设单程时间为85分钟)
        # 上下行需要2倍车辆
        vehicles = (85 / interval) * 2
        total_vehicles += vehicles

        # 载客率偏差 (基于乘客需求调整)
        # 假设每辆车容量为100人
        capacity = 100
        expected_passengers = demand * 500  # 缩放因子

        # 计算载客率
        load_factor = expected_passengers / (capacity * vehicles / 2)

        # 计算空载/超员惩罚 (理想载客率为0.8)
        ideal_load = 0.8
        over_empty = abs(load_factor - ideal_load)
        total_over_empty += over_empty

    # 计算平均值
    avg_wait_time = total_wait_time / TIME_SLOTS
    avg_vehicles = total_vehicles / TIME_SLOTS
    avg_over_empty = total_over_empty / TIME_SLOTS

    # 目标函数（最小化）
    z = ALPHA * avg_wait_time + BETA * avg_vehicles + GAMMA * avg_over_empty
    return z


# 适应度函数（转换为适应度，值越大越优）
def fitness(individual):
    obj_value = objective_function(individual)
    return 1 / (obj_value + 0.001)  # 适应度为目标函数倒数（最大化适应度），避免除零


# 初始化粒子群
def initialize_particles():
    particles = []
    velocities = []
    personal_best_positions = []
    personal_best_scores = []

    for _ in range(POP_SIZE):
        # 随机初始化粒子位置（发车间隔）
        particle = [random.randint(low, high) for low, high in INTERVAL_RANGE]
        particles.append(particle)

        # 随机初始化粒子速度（发车间隔变化量）
        velocity = [random.uniform(-(high - low) / 2, (high - low) / 2) for low, high in INTERVAL_RANGE]
        velocities.append(velocity)

        # 初始化个体最优位置和分数
        personal_best_positions.append(particle.copy())
        personal_best_scores.append(fitness(particle))

    return particles, velocities, personal_best_positions, personal_best_scores


# 更新粒子速度和位置
def update_particles(particles, velocities, personal_best_positions, global_best_position, w):
    new_particles = []
    new_velocities = []

    for i in range(POP_SIZE):
        particle = particles[i]
        velocity = velocities[i]
        p_best = personal_best_positions[i]
        g_best = global_best_position

        new_velocity = []
        new_particle = []

        for j in range(TIME_SLOTS):
            # 更新速度
            low, high = INTERVAL_RANGE[j]
            v = w * velocity[j] + \
                C1 * random.random() * (p_best[j] - particle[j]) + \
                C2 * random.random() * (g_best[j] - particle[j])

            # 速度边界限制
            max_velocity = (high - low) / 2
            if v > max_velocity:
                v = max_velocity
            elif v < -max_velocity:
                v = -max_velocity

            new_velocity.append(v)

            # 更新位置
            new_pos = particle[j] + v

            # 位置边界限制
            new_pos = int(round(new_pos))
            if new_pos < low:
                new_pos = low
            elif new_pos > high:
                new_pos = high

            new_particle.append(new_pos)

        new_particles.append(new_particle)
        new_velocities.append(new_velocity)

    return new_particles, new_velocities


# 粒子群算法主流程
def particle_swarm_optimization():
    # 初始化粒子群
    particles, velocities, personal_best_positions, personal_best_scores = initialize_particles()

    # 初始化全局最优
    global_best_index = np.argmax(personal_best_scores)
    global_best_position = personal_best_positions[global_best_index].copy()
    global_best_score = personal_best_scores[global_best_index]

    best_fitness_history = [global_best_score]

    print("开始粒子群优化...")

    for gen in range(GEN_MAX):
        # 动态惯性权重（线性递减）
        w = W_MAX - (W_MAX - W_MIN) * (gen / GEN_MAX)

        # 更新粒子速度和位置
        particles, velocities = update_particles(
            particles, velocities, personal_best_positions,
            global_best_position, w
        )

        # 更新个体最优和全局最优
        for i in range(POP_SIZE):
            current_fitness = fitness(particles[i])

            # 更新个体最优
            if current_fitness > personal_best_scores[i]:
                personal_best_scores[i] = current_fitness
                personal_best_positions[i] = particles[i].copy()

            # 更新全局最优
            if current_fitness > global_best_score:
                global_best_score = current_fitness
                global_best_position = particles[i].copy()

        best_fitness_history.append(global_best_score)

        # 输出当前代的最优解
        if gen % 20 == 0:
            best_obj_value = objective_function(global_best_position)
            print(f"Generation {gen}, Best Fitness: {global_best_score:.6f}, Best Objective: {best_obj_value:.6f}")

    return global_best_position, global_best_score, best_fitness_history


# 运行粒子群算法
print("开始读取公交数据...")
UP_DATA, DOWN_DATA = load_bus_data()
print("公交数据读取完成")

print("开始计算乘客需求...")
PASSENGER_DEMAND = calculate_passenger_demand()
print("乘客需求计算完成")

print("开始运行粒子群算法优化公交发车间隔...")
best_interval, best_fit, fitness_history = particle_swarm_optimization()

# 输出结果
print("\n" + "=" * 60)
print("粒子群算法优化结果")
print("=" * 60)

print("\n最优发车间隔（对应5:00-23:00各时段）：", best_interval)
print("最优适应度：", best_fit)
print("最优目标函数值：", objective_function(best_interval))

# 计算最终方案指标
total_wait_time = sum([d / 2 for d in best_interval])
avg_wait = total_wait_time / TIME_SLOTS
total_vehicles = sum([(85 / d) * 2 for d in best_interval])
vehicle_num = int(np.ceil(total_vehicles / TIME_SLOTS))

print(f"\n平均候车时间：{avg_wait:.2f}分钟")
print(f"所需车辆数：{vehicle_num}辆")

# 输出各时段详细安排
print("\n各时段发车间隔安排：")
time_labels = [f"{5 + i}:00-{6 + i}:00" for i in range(18)]
for i, (label, interval) in enumerate(zip(time_labels, best_interval)):
    period_type = "高峰" if i in [2, 3, 13, 14] else "平峰"
    demand_level = "高" if PASSENGER_DEMAND[i] > 0.7 else "中" if PASSENGER_DEMAND[i] > 0.4 else "低"
    print(f"{label}: {interval}分钟 ({period_type}, 需求{demand_level})")

# 输出优化过程总结
print("\n" + "=" * 60)
print("优化过程总结")
print("=" * 60)
print(f"总迭代次数: {GEN_MAX}")
print(f"最终迭代适应度: {fitness_history[-1]:.6f}")
print(f"适应度提升: {(fitness_history[-1] - fitness_history[0]) / fitness_history[0] * 100:.2f}%")

