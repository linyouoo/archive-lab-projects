import pandas as pd

class KnowledgeGraphTableBuilder:
    def __init__(self, knowledge_graph):
        self.kg = knowledge_graph

    def build_triple_table(self):
        # 构建三元组表
        triple_table = []
        for s, p, o in self.kg:
            triple_table.append((s, p, o))
        return triple_table

    def build_attribute_table(self):
        # 构建属性表
        attribute_table = {}


        for s, p, o in self.kg:
            if s not in attribute_table:
                attribute_table[s] = {}
                if p not in attribute_table:
                    attribute_table[s][p]= None
            attribute_table[s][p] = o
        return attribute_table

    def build_vertical_table(self):
        # 构建垂直划分表
        vertical_table = {}
        for s, p, o in self.kg:
            if p not in vertical_table:
                vertical_table[p] = {}
            vertical_table[p][s] = o
        return vertical_table

    def build_full_index_table(self):
        # 构建全索引表
        pso_index_table = []
        pso_sorted= sorted(self.kg, key=lambda x : x[1])
        for row in pso_sorted:
            new_row=[row[1],row[0],row[2]]
            pso_index_table.append(new_row)
        return pso_index_table

knowledge_graph = {
    ('张三', '年龄', '30'),
    ('张三', '朋友', '李四'),
    ('张三', '儿子', '张三一'),
    ('张三', '妻子', '赵玉'),
    ('张三', '职业', '律师'),
    ('张三', '哥哥', '张二'),
    ('张三一', '年龄', '5'),
    ('张三一', '母亲', '赵玉'),
    ('赵玉', '年龄', '29'),
    ('张二', '年龄', '33'),
    ('张二', '情敌', '李四'),
    ('张二', '职业', '工人'),
    ('张二', '母亲', '赵玉'),
    ('李四', '年龄', '35'),
    ('王五', '朋友', '李四'),
    ('王五', '情敌', '张三'),
    ('王五', '职业', '工程师'),
    ('王五', '朋友', '赵四'),
}

builder = KnowledgeGraphTableBuilder(knowledge_graph)
triple_table = builder.build_triple_table()
attribute_table = builder.build_attribute_table()
vertical_table = builder.build_vertical_table()
full_psoindex_table = builder.build_full_index_table()
column=['主语','谓语','宾语']
test_triple=pd.DataFrame(columns=column,data=triple_table)
test_triple.to_csv('test-triple.csv')
column=['谓语','主语','宾语']
test_full_psoindex=pd.DataFrame(columns=column,data=full_psoindex_table)
test_full_psoindex.to_csv('test-fullpso.csv')

# 输出属性表CSV
# 转换为适合CSV的格式：主语、属性、值
attribute_data = []
for subject, attributes in attribute_table.items():
    for attr, value in attributes.items():
        attribute_data.append([subject, attr, value])
test_attribute = pd.DataFrame(attribute_data, columns=['主语', '属性', '值'])
test_attribute.to_csv('test-attribute.csv', index=False)

# 输出结果以验证
print(builder.kg)
print("三元组表:", triple_table)
print("属性表:", attribute_table)
print("垂直表:", vertical_table)
print("全索引表:", full_psoindex_table)
