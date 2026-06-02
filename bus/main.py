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
POP_SIZE = 50  # 种群规模
GEN_MAX = 100  # 最大迭代次数
CROSS_RATE = 0.7  # 交叉概率
MUTATE_RATE = 0.1  # 变异概率
ALPHA = 0.4  # 候车时间权重
BETA = 0.3  # 车辆数权重
GAMMA = 0.3  # 空载/超员权重
CLONE_RATE = 0.3  # 克隆比例
MEMORY_SIZE = 10  # 记忆库大小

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
    return 1 / (z + 0.001)  # 适应度为目标函数倒数（最大化适应度），避免除零


# 计算个体间的相似度（欧氏距离）
def similarity(individual1, individual2):
    distance = np.sqrt(sum((a - b) ** 2 for a, b in zip(individual1, individual2)))
    max_distance = np.sqrt(sum((high - low) ** 2 for low, high in INTERVAL_RANGE))
    return 1 - distance / max_distance  # 相似度，0-1之间


# 计算抗体浓度
def calculate_concentration(population, individual):
    similar_count = 0
    similarity_threshold = 0.7  # 相似度阈值

    for other in population:
        if similarity(individual, other) > similarity_threshold:
            similar_count += 1

    return similar_count / len(population)


# 免疫选择（基于适应度和浓度）
def immune_select(population, fitness_scores, clone_num):
    # 计算每个个体的浓度
    concentrations = [calculate_concentration(population, ind) for ind in population]

    # 计算期望繁殖概率（适应度高且浓度低的个体更优）
    total_fitness = sum(fitness_scores)
    expect_probs = []
    for i in range(len(population)):
        # 平衡适应度和浓度：期望概率 = 适应度 / 浓度
        # 避免除零，给浓度加一个小值
        expect_prob = fitness_scores[i] / (concentrations[i] + 0.001)
        expect_probs.append(expect_prob)

    # 归一化期望概率
    total_expect = sum(expect_probs)
    if total_expect > 0:
        expect_probs = [prob / total_expect for prob in expect_probs]
    else:
        expect_probs = [1.0 / len(population)] * len(population)

    # 选择要克隆的个体
    selected_indices = random.choices(range(len(population)), weights=expect_probs, k=clone_num)
    return [population[i] for i in selected_indices]


# 克隆操作
def clone_operation(selected_individuals, clone_factor=2):
    clones = []
    for individual in selected_individuals:
        num_clones = max(1, int(clone_factor * (1 + random.random())))
        for _ in range(num_clones):
            clones.append(individual.copy())
    return clones


# 免疫变异（基于相似度的自适应变异）
def immune_mutate(clones, original_population):
    mutated_clones = []
    for clone in clones:
        mutated_clone = clone.copy()

        for i in range(TIME_SLOTS):
            # 自适应变异概率：相似度高的个体变异概率更大
            avg_similarity = np.mean([similarity(mutated_clone, ind) for ind in original_population])
            adaptive_mutate_rate = MUTATE_RATE * (1 + avg_similarity)

            if random.random() < adaptive_mutate_rate:
                low, high = INTERVAL_RANGE[i]
                mutated_clone[i] = random.randint(low, high)

        mutated_clones.append(mutated_clone)
    return mutated_clones


# 记忆库更新
def update_memory(memory, new_individuals, fitness_scores, memory_size=MEMORY_SIZE):
    # 合并记忆库和新个体
    candidates = memory + new_individuals
    candidate_fitness = [fitness(ind) for ind in candidates]

    # 按适应度排序，选择最优的个体进入记忆库
    sorted_indices = np.argsort(candidate_fitness)[::-1]  # 降序排列
    new_memory = [candidates[i] for i in sorted_indices[:memory_size]]

    return new_memory


# 种群更新（加入记忆库个体）
def update_population(population, clones, memory, pop_size=POP_SIZE):
    # 合并当前种群、克隆体和记忆库
    all_individuals = population + clones + memory

    # 计算所有个体的适应度
    fitness_scores = [fitness(ind) for ind in all_individuals]

    # 选择适应度最高的个体组成新种群
    sorted_indices = np.argsort(fitness_scores)[::-1]
    new_population = [all_individuals[i] for i in sorted_indices[:pop_size]]

    return new_population


# 免疫算法主流程
def immune_algorithm():
    # 初始化种群和记忆库
    population = init_population()
    memory = []

    best_fitness = 0
    best_individual = None

    for gen in range(GEN_MAX):
        # 计算适应度
        fitness_scores = [fitness(ind) for ind in population]

        # 记录最优个体
        current_best_idx = np.argmax(fitness_scores)
        if fitness_scores[current_best_idx] > best_fitness:
            best_fitness = fitness_scores[current_best_idx]
            best_individual = population[current_best_idx].copy()

        # 免疫选择
        clone_num = int(POP_SIZE * CLONE_RATE)
        selected_individuals = immune_select(population, fitness_scores, clone_num)

        # 克隆操作
        clones = clone_operation(selected_individuals)

        # 免疫变异
        mutated_clones = immune_mutate(clones, population)

        # 更新记忆库
        memory = update_memory(memory, mutated_clones, [fitness(ind) for ind in mutated_clones])

        # 种群更新
        population = update_population(population, mutated_clones, memory)

        # 输出当前代的最优解
        if gen % 20 == 0:
            print(f"Generation {gen}, Best Fitness: {best_fitness:.6f}")

    return best_individual, best_fitness


# 运行免疫算法
print("开始读取公交数据...")
UP_DATA, DOWN_DATA = load_bus_data()
print("公交数据读取完成")

print("开始计算乘客需求...")
PASSENGER_DEMAND = calculate_passenger_demand()
print("乘客需求计算完成")

print("开始运行免疫算法优化公交发车间隔...")
best_interval, best_fit = immune_algorithm()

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