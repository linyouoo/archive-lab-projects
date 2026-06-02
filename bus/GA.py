import numpy as np
import random
import pandas as pd
from collections import defaultdict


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
POP_SIZE = 50  # 种群规模
GEN_MAX = 100  # 最大迭代次数
CROSS_RATE = 0.7  # 交叉概率
MUTATE_RATE = 0.1  # 变异概率
ELITE_SIZE = 5  # 精英保留数量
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


# 生成初始种群（每个个体为18个时段的发车间隔）
def init_population():
    pop = []
    for _ in range(POP_SIZE):
        individual = [random.randint(low, high) for low, high in INTERVAL_RANGE]
        pop.append(individual)
    return pop


# 适应度函数（计算目标函数值，值越小越优）
def fitness(individual):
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

    # 为了适应遗传算法的选择操作，返回目标函数的倒数（最大化适应度）
    return 1 / (z + 0.001)  # 避免除零


# 选择操作（轮盘赌选择 + 精英保留）
def selection(population, fitness_scores):
    # 计算适应度总和
    total_fitness = sum(fitness_scores)

    # 计算选择概率
    if total_fitness > 0:
        probabilities = [score / total_fitness for score in fitness_scores]
    else:
        probabilities = [1.0 / len(population)] * len(population)

    # 精英保留：选择适应度最高的前ELITE_SIZE个个体
    elite_indices = np.argsort(fitness_scores)[-ELITE_SIZE:][::-1]
    elite_population = [population[i] for i in elite_indices]

    # 轮盘赌选择剩下的个体
    selected_indices = random.choices(range(len(population)), weights=probabilities, k=POP_SIZE - ELITE_SIZE)
    selected_population = [population[i] for i in selected_indices]

    return elite_population + selected_population


# 交叉操作（单点交叉）
def crossover(parent1, parent2):
    child1 = parent1.copy()
    child2 = parent2.copy()

    if random.random() < CROSS_RATE:
        # 随机选择交叉点
        crossover_point = random.randint(1, TIME_SLOTS - 1)

        # 执行交叉
        child1 = parent1[:crossover_point] + parent2[crossover_point:]
        child2 = parent2[:crossover_point] + parent1[crossover_point:]

        # 确保交叉后的个体在合法范围内
        for i in range(TIME_SLOTS):
            low, high = INTERVAL_RANGE[i]
            child1[i] = max(low, min(high, child1[i]))
            child2[i] = max(low, min(high, child2[i]))

    return child1, child2


# 变异操作
def mutation(individual):
    mutated_individual = individual.copy()

    for i in range(TIME_SLOTS):
        if random.random() < MUTATE_RATE:
            low, high = INTERVAL_RANGE[i]
            # 在当前值附近随机变异
            mutation_range = max(1, (high - low) // 4)
            new_value = mutated_individual[i] + random.randint(-mutation_range, mutation_range)
            # 确保在合法范围内
            mutated_individual[i] = max(low, min(high, new_value))

    return mutated_individual


# 遗传算法主流程
def genetic_algorithm():
    # 初始化种群
    population = init_population()

    # 记录历史最优解
    best_fitness_history = []
    best_individual_history = []

    # 记录每代最优适应度
    best_fitness_overall = 0
    best_individual_overall = None

    for gen in range(GEN_MAX):
        # 计算适应度
        fitness_scores = [fitness(ind) for ind in population]

        # 记录当前代最优个体
        current_best_idx = np.argmax(fitness_scores)
        current_best_fitness = fitness_scores[current_best_idx]
        current_best_individual = population[current_best_idx].copy()

        # 更新历史最优
        if current_best_fitness > best_fitness_overall:
            best_fitness_overall = current_best_fitness
            best_individual_overall = current_best_individual.copy()

        # 保存历史数据
        best_fitness_history.append(current_best_fitness)
        best_individual_history.append(current_best_individual)

        # 选择
        selected_population = selection(population, fitness_scores)

        # 交叉和变异产生新一代种群
        new_population = []

        # 保留精英
        new_population.extend(selected_population[:ELITE_SIZE])

        # 生成新个体
        while len(new_population) < POP_SIZE:
            # 随机选择父代
            parent1_idx = random.randint(0, len(selected_population) - 1)
            parent2_idx = random.randint(0, len(selected_population) - 1)

            parent1 = selected_population[parent1_idx]
            parent2 = selected_population[parent2_idx]

            # 交叉
            child1, child2 = crossover(parent1, parent2)

            # 变异
            child1 = mutation(child1)
            child2 = mutation(child2)

            new_population.append(child1)
            if len(new_population) < POP_SIZE:
                new_population.append(child2)

        population = new_population

        # 输出当前代信息
        if gen % 20 == 0:
            avg_fitness = np.mean(fitness_scores)
            print(f"Generation {gen}, Best Fitness: {current_best_fitness:.6f}, Avg Fitness: {avg_fitness:.6f}")

    return best_individual_overall, best_fitness_overall, best_fitness_history, best_individual_history


# 运行遗传算法
print("开始读取公交数据...")
UP_DATA, DOWN_DATA = load_bus_data()
print("公交数据读取完成")

print("开始计算乘客需求...")
PASSENGER_DEMAND = calculate_passenger_demand()
print("乘客需求计算完成")

print("开始运行遗传算法优化公交发车间隔...")
best_interval, best_fit, fitness_history, individual_history = genetic_algorithm()

print("\n最优发车间隔（对应5:00-23:00各时段）：", best_interval)
print("最优适应度：", best_fit)

# 计算最终方案指标
total_wait_time = sum([d / 2 for d in best_interval])
avg_wait = total_wait_time / TIME_SLOTS
total_vehicles = sum([(85 / d) * 2 for d in best_interval])
vehicle_num = int(np.ceil(total_vehicles / TIME_SLOTS))

print(f"平均候车时间：{avg_wait:.2f}分钟")
print(f"所需车辆数：{vehicle_num}辆")

# 输出各时段详细安排
print("\n各时段发车间隔安排：")
time_labels = [f"{5 + i}:00-{6 + i}:00" for i in range(18)]
for i, (label, interval) in enumerate(zip(time_labels, best_interval)):
    period_type = "高峰" if i in [2, 3, 13, 14] else "平峰"
    demand_level = "高" if PASSENGER_DEMAND[i] > 0.7 else "中" if PASSENGER_DEMAND[i] > 0.4 else "低"
    print(f"{label}: {interval}分钟 ({period_type}, 需求{demand_level})")

# 算法性能分析
print("\n=== 算法性能分析 ===")
print(f"总迭代次数: {GEN_MAX}")
print(f"种群规模: {POP_SIZE}")
print(f"交叉概率: {CROSS_RATE}")
print(f"变异概率: {MUTATE_RATE}")
print(f"精英保留数量: {ELITE_SIZE}")

# 计算收敛速度（达到最优值90%的代数）
target_fitness = best_fit * 0.9
convergence_gen = 0
for i, fit in enumerate(fitness_history):
    if fit >= target_fitness:
        convergence_gen = i
        break
print(f"收敛速度: 在第{convergence_gen}代达到最优值的90%")

# 计算解的质量稳定性
last_10_fitness = fitness_history[-10:] if len(fitness_history) >= 10 else fitness_history
stability = np.std(last_10_fitness) / np.mean(last_10_fitness) if np.mean(last_10_fitness) > 0 else 0
print(f"解的质量稳定性: {stability:.6f} (越小越稳定)")