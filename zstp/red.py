import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['SimHei']  # 支持中文显示

# 定义《红楼梦》相关的头实体、关系和尾实体
subject = [
    '贾宝玉', '贾宝玉', '贾宝玉', '贾宝玉', '贾宝玉', '林黛玉', '林黛玉', '林黛玉',
    '薛宝钗', '薛宝钗', '贾母', '王熙凤', '贾政', '王夫人', '袭人', '晴雯',
    '史湘云', '探春', '大观园', '怡红院', '元春', '惜春', '迎春', '贾母', '贾政', '探春'
]
property = [
    '表妹', '妻子', '祖母', '丫鬟', '居住于', '表哥', '居住于', '朋友',
    '丈夫', '居住于', '孙子', '丈夫', '妻子', '儿子', '主仆', '主仆',
    '朋友', '父亲', '包含', '主人', '弟弟', '姐姐', '姐姐', '孙女', '女儿', '妹妹'
]
object = [
    '林黛玉', '薛宝钗', '贾母', '袭人', '怡红院', '贾宝玉', '潇湘馆', '史湘云',
    '贾宝玉', '蘅芜苑', '贾宝玉', '贾琏', '王夫人', '贾宝玉', '贾宝玉', '贾宝玉',
    '林黛玉', '贾政', '怡红院', '贾宝玉', '贾宝玉', '探春', '元春', '元春', '元春', '惜春'
]

# 创建数据框
df = pd.DataFrame({'head': subject, 'relation': property, 'tail': object})

# 构建知识图谱
G = nx.Graph()
for _, row in df.iterrows():
    G.add_edge(row['head'], row['tail'], label=row['relation'])

# 可视化知识图谱
pos = nx.spring_layout(G, seed=42, k=0.9)
labels = nx.get_edge_attributes(G, 'label')
plt.figure(figsize=(12, 10))
nx.draw(G, pos, with_labels=True, font_size=10, node_size=700, node_color='lightcoral', edge_color='gray', alpha=0.6)
nx.draw_networkx_edge_labels(G, pos, edge_labels=labels, font_size=8, label_pos=0.3, verticalalignment='baseline')
plt.title('《红楼梦》知识图谱')
plt.show()

# 基本统计信息
num_nodes = G.number_of_nodes()
num_edges = G.number_of_edges()
print(f'节点数量: {num_nodes}')
print(f'边数量: {num_edges}')
print(f'边与节点比率: {round(num_edges / num_nodes, 2)}')

# 度中心性分析（节点关联边）
degree_centrality = nx.degree_centrality(G)
for node, centrality in degree_centrality.items():
    print(f'{node}: 度中心性 = {centrality:.2f}')

# 介数中心性（节点位于最短路径上的频率）
betweenness_centrality = nx.betweenness_centrality(G)
for node, centrality in betweenness_centrality.items():
    print(f'{node} 的介数中心性: {centrality:.2f}')

# 紧密中心性（节点到其他节点的平均距离）
closeness_centrality = nx.closeness_centrality(G)
for node, centrality in closeness_centrality.items():
    print(f'{node} 的紧密中心性: {centrality:.2f}')

# 可视化三种中心性度量
plt.figure(figsize=(15, 10))

# 度中心性可视化
plt.subplot(131)
nx.draw(G, pos, with_labels=True, font_size=10,
        node_size=[v * 3000 for v in degree_centrality.values()],
        node_color=list(degree_centrality.values()), cmap=plt.cm.Blues,
        edge_color='gray', alpha=0.6)
plt.title('度中心性')

# 介数中心性可视化
plt.subplot(132)
nx.draw(G, pos, with_labels=True, font_size=10,
        node_size=[v * 3000 for v in betweenness_centrality.values()],
        node_color=list(betweenness_centrality.values()), cmap=plt.cm.Oranges,
        edge_color='gray', alpha=0.6)
plt.title('介数中心性')

# 紧密中心性可视化
plt.subplot(133)
nx.draw(G, pos, with_labels=True, font_size=10,
        node_size=[v * 3000 for v in closeness_centrality.values()],
        node_color=list(closeness_centrality.values()), cmap=plt.cm.Greens,
        edge_color='gray', alpha=0.6)
plt.title('紧密中心性')

plt.tight_layout()
plt.show()

# 寻找最短路径
source_node = '林黛玉'
target_node = '贾宝玉'

# 查找最短路径
shortest_path = nx.shortest_path(G, source=source_node, target=target_node)

# 可视化最短路径
plt.figure(figsize=(10, 8))
path_edges = [(shortest_path[i], shortest_path[i + 1]) for i in range(len(shortest_path) - 1)]
nx.draw(G, pos, with_labels=True, font_size=10, node_size=700, node_color='lightcoral', edge_color='gray', alpha=0.6)
nx.draw_networkx_edges(G, pos, edgelist=path_edges, edge_color='red', width=2)
plt.title(f'从 {source_node} 到 {target_node} 的最短路径')
plt.show()
print('最短路径:', shortest_path)