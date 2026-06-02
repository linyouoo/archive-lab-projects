import numpy as np
import random
import pandas as pd

# 重新设计参数
POP_SIZE = 80
GEN_MAX = 150
CROSS_RATE = 0.8
MUTATE_RATE = 0.15
ELITE_SIZE = 8

# 时段划分
TIME_SLOTS = 18
# 更严格的发车间隔范围
INTERVAL_RANGE = [(4, 12), (2, 8), (1, 5), (1, 5), (2, 8), (3, 10),
                  (3, 10), (3, 10), (3, 10), (3, 10), (3, 10), (2, 8),
                  (1, 5), (2, 8), (3, 10), (4, 12), (5, 15), (6, 20)]

# 实际运营参数
BUS_CAPACITY = 80
ROUND_TRIP_TIME = 85  # 往返时间
OPERATION_HOURS = 18  # 总运营小时数


def load_bus_data():
    print("开始读取公交数据...")
    df = pd.read_excel('公交上下行合并数据.xlsx')
    print("公交数据读取完成")
    return df


def preprocess_data(df):
    print("开始计算乘客需求...")
    time_mapping = {
        '5:00-6:00': 0, '6:00-7:00': 1, '7:00-8:00': 2, '8:00-9:00': 3,
        '9:00-10:00': 4, '10:00-11:00': 5, '11:00-12:00': 6, '12:00-13:00': 7,
        '13:00-14:00': 8, '14:00-15:00': 9, '15:00-16:00': 10, '16:00-17:00': 11,
        '17:00-18:00': 12, '18:00-19:00': 13, '19:00-20:00': 14, '20:00-21:00': 15,
        '21:00-22:00': 16, '22:00-23:00': 17
    }

    df['时段索引'] = df['时间组'].map(time_mapping)
    passenger_demand = np.zeros(TIME_SLOTS)

    for i in range(TIME_SLOTS):
        period_data = df[df['时段索引'] == i]
        passenger_demand[i] = period_data['人数'].sum()

    print("乘客需求计算完成")
    return passenger_demand


# 加载数据
bus_df = load_bus_data()
passenger_demand = preprocess_data(bus_df)


def calculate_required_vehicles(intervals):
    """计算所需的最小车队规模"""
    max_vehicles_per_period = 0
    for interval in intervals:
        vehicles = ROUND_TRIP_TIME / interval
        max_vehicles_per_period = max(max_vehicles_per_period, vehicles)
    return int(np.ceil(max_vehicles_per_period)) * 2  # 上下行


def calculate_average_waiting_time(intervals):
    """计算平均候车时间"""
    total_interval = sum(intervals)
    return total_interval / (2 * TIME_SLOTS)


def fitness(individual):
    """修正的适应度函数"""
    total_cost = 0
    total_penalty = 0

    # 计算所需车队规模
    fleet_size = calculate_required_vehicles(individual)

    for i in range(TIME_SLOTS):
        interval = individual[i]
        demand = passenger_demand[i]

        # 实际运输能力计算
        # 该时段内每辆车的运输趟次
        trips_per_bus = 60 / interval
        # 该时段内总运输能力
        total_capacity = fleet_size * trips_per_bus * BUS_CAPACITY

        # 载客率
        if total_capacity > 0:
            load_rate = demand / total_capacity
        else:
            load_rate = 0

        # 基础成本
        wait_cost = (interval / 2) * 10  # 候车时间成本（放大权重）
        vehicle_cost = fleet_size * 0.5  # 车辆成本

        # 惩罚项（大幅增加惩罚力度）
        penalty = 0
        if load_rate > 1.0:  # 超载惩罚
            penalty += (load_rate - 1.0) * 10000
        elif load_rate < 0.3:  # 严重空载惩罚
            penalty += (0.3 - load_rate) * 5000

        # 发车间隔合理性惩罚
        if interval < 1:
            penalty += 10000
        if interval > 30:
            penalty += 5000

        total_cost += wait_cost + vehicle_cost
        total_penalty += penalty

    # 总成本（基础成本 + 惩罚）
    final_cost = total_cost + total_penalty

    # 适应度（最小化问题转为最大化）
    return 1 / (final_cost + 1)


def init_population():
    """改进的初始化"""
    pop = []
    for _ in range(POP_SIZE):
        individual = []
        for i in range(TIME_SLOTS):
            demand = passenger_demand[i]
            low, high = INTERVAL_RANGE[i]

            # 基于需求的智能初始化
            if demand > 25000:  # 极端高峰
                interval = random.randint(1, 3)
            elif demand > 15000:  # 高峰
                interval = random.randint(2, 5)
            elif demand > 8000:  # 次高峰
                interval = random.randint(3, 8)
            elif demand > 3000:  # 平峰
                interval = random.randint(5, 12)
            else:  # 低峰
                interval = random.randint(8, 20)

            individual.append(min(high, max(low, interval)))
        pop.append(individual)
    return pop


def select(pop, fitness_scores):
    """选择操作"""
    elite_indices = np.argsort(fitness_scores)[-ELITE_SIZE:]
    elites = [pop[i] for i in elite_indices]

    remaining_size = POP_SIZE - ELITE_SIZE
    total_fitness = sum(fitness_scores)

    if total_fitness > 0:
        probs = [score / total_fitness for score in fitness_scores]
        selected = random.choices(pop, weights=probs, k=remaining_size)
    else:
        selected = random.choices(pop, k=remaining_size)

    return elites + selected


def crossover(parent1, parent2):
    """交叉操作"""
    if random.random() < CROSS_RATE:
        point = random.randint(1, TIME_SLOTS - 2)
        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]
        return child1, child2
    return parent1, parent2


def mutate(individual):
    """变异操作"""
    mutated = individual.copy()
    for i in range(TIME_SLOTS):
        if random.random() < MUTATE_RATE:
            low, high = INTERVAL_RANGE[i]
            mutated[i] = random.randint(low, high)
    return mutated


def genetic_algorithm():
    """主算法"""
    print("\n遗传算法迭代")
    pop = init_population()
    best_fitness = 0
    best_individual = None

    for gen in range(GEN_MAX):
        fitness_scores = [fitness(ind) for ind in pop]
        current_best_idx = np.argmax(fitness_scores)
        current_best_fitness = fitness_scores[current_best_idx]

        if current_best_fitness > best_fitness:
            best_fitness = current_best_fitness
            best_individual = pop[current_best_idx].copy()

        avg_fitness = np.mean(fitness_scores)

        if (gen + 1) % 10 == 0:  # 每10代显示一次进度
            print(f"Gen {gen + 1:3d}: Best = {best_fitness:.6f}, Avg = {avg_fitness:.6f}")

        # 选择、交叉、变异
        selected = select(pop, fitness_scores)
        next_pop = selected[:ELITE_SIZE]

        for i in range(ELITE_SIZE, POP_SIZE, 2):
            idx1, idx2 = random.sample(range(len(selected)), 2)
            parent1, parent2 = selected[idx1], selected[idx2]
            child1, child2 = crossover(parent1, parent2)
            next_pop.append(mutate(child1))
            if len(next_pop) < POP_SIZE:
                next_pop.append(mutate(child2))

        pop = next_pop[:POP_SIZE]

    return best_individual, best_fitness


# 运行优化
best_intervals, best_fit = genetic_algorithm()

# 计算平均候车时间和所需车辆数
avg_wait_time = calculate_average_waiting_time(best_intervals)
fleet_size = calculate_required_vehicles(best_intervals)

# 输出结果
print("\n" + "=" * 50)
print("优化结果")
print("=" * 50)
print(f"最优发车间隔（对应5:00-23:00各时段）： {best_intervals}")
print(f"最优适应度： {best_fit}")
print(f"平均候车时间：{avg_wait_time:.2f}分钟")
print(f"所需车辆数：{fleet_size}辆")

# 各时段分析
print("\n各时段发车间隔安排：")
time_labels = ['5:00-6:00', '6:00-7:00', '7:00-8:00', '8:00-9:00', '9:00-10:00', '10:00-11:00',
               '11:00-12:00', '12:00-13:00', '13:00-14:00', '14:00-15:00', '15:00-16:00', '16:00-17:00',
               '17:00-18:00', '18:00-19:00', '19:00-20:00', '20:00-21:00', '21:00-22:00', '22:00-23:00']


# 定义需求分类函数
def get_demand_level(demand):
    if demand > 15000:
        return "高峰, 需求高"
    elif demand > 8000:
        return "高峰, 需求中"
    elif demand > 3000:
        return "平峰, 需求中"
    else:
        return "平峰, 需求低"


# 定义时段分类函数
def get_period_type(demand, hour):
    if hour in [2, 3]:  # 7-9点是典型早高峰
        return "高峰"
    elif hour in [12, 13]:  # 17-19点是典型晚高峰
        return "高峰"
    elif demand > 15000:
        return "高峰"
    elif demand > 8000:
        return "次高峰"
    else:
        return "平峰"


for i in range(TIME_SLOTS):
    interval = best_intervals[i]
    demand = passenger_demand[i]
    period_type = get_period_type(demand, i)
    demand_level = get_demand_level(demand)
    print(f"{time_labels[i]}: {interval}分钟 ({period_type}, {demand_level})")