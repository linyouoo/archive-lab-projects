import pandas as pd

class KnowledgeGraphTableBuilder:
    def __init__(self, knowledge_graph):
        self.kg = knowledge_graph

    def build_triple_table(self):
        triple_table = []
        for s, p, o in self.kg:
            triple_table.append((s, p, o))
        return triple_table

    def build_attribute_table(self):
        attribute_table = {}
        for s, p, o in self.kg:
            if s not in attribute_table:
                attribute_table[s] = {}
            attribute_table[s][p] = o
        return attribute_table

    def build_vertical_table(self):
        vertical_table = {}
        for s, p, o in self.kg:
            if p not in vertical_table:
                vertical_table[p] = {}
            vertical_table[p][s] = o
        return vertical_table



    def build_full_index_table_sop(self):
        # 全索引表 SOP
        sop_index_table = []
        for s, p, o in self.kg:
            sop_index_table.append([s, p, o])
        sop_sorted = sorted(sop_index_table, key=lambda x: (x[0], x[1]))
        return sop_sorted

    def build_full_index_table_pos(self):
        # 全索引表 POS
        pos_index_table = []
        for s, p, o in self.kg:
            pos_index_table.append([p, o, s])
        pos_sorted = sorted(pos_index_table, key=lambda x: (x[0], x[1]))
        return pos_sorted

    def build_full_index_table_ops(self):
        # 全索引表 OPS
        ops_index_table = []
        for s, p, o in self.kg:
            ops_index_table.append([o, p, s])
        ops_sorted = sorted(ops_index_table, key=lambda x: (x[0], x[1]))
        return ops_sorted

    def build_full_index_table_osp(self):
        # 全索引表 OSP
        osp_index_table = []
        for s, p, o in self.kg:
            osp_index_table.append([o, s, p])
        osp_sorted = sorted(osp_index_table, key=lambda x: (x[0], x[1]))
        return osp_sorted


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

# 构建所有表
triple_table = builder.build_triple_table()
attribute_table = builder.build_attribute_table()
vertical_table = builder.build_vertical_table()
full_sop_index_table = builder.build_full_index_table_sop()
full_pos_index_table = builder.build_full_index_table_pos()
full_ops_index_table = builder.build_full_index_table_ops()
full_osp_index_table = builder.build_full_index_table_osp()

# 保存为 CSV
pd.DataFrame(triple_table, columns=['主语', '谓语', '宾语']).to_csv('test-triple.csv', index=False)
pd.DataFrame(full_sop_index_table, columns=['主语', '谓语', '宾语']).to_csv('test-fullsop.csv', index=False)
pd.DataFrame(full_pos_index_table, columns=['谓语', '宾语', '主语']).to_csv('test-fullpos.csv', index=False)
pd.DataFrame(full_ops_index_table, columns=['宾语', '谓语', '主语']).to_csv('test-fullops.csv', index=False)
pd.DataFrame(full_osp_index_table, columns=['宾语', '主语', '谓语']).to_csv('test-fullosp.csv', index=False)

# 输出垂直表CSV
# 转换为适合CSV的格式：谓语、主语、值
vertical_data = []
for predicate, subjects in vertical_table.items():
    for subject, value in subjects.items():
        vertical_data.append([predicate, subject, value])
test_vertical = pd.DataFrame(vertical_data, columns=['谓语', '主语', '值'])
test_vertical.to_csv('test-vertical.csv', index=False)

# 输出属性表CSV
# 转换为适合CSV的格式：主语、属性、值
attribute_data = []
for subject, attributes in attribute_table.items():
    for attr, value in attributes.items():
        attribute_data.append([subject, attr, value])
test_attribute = pd.DataFrame(attribute_data, columns=['主语', '属性', '值'])
test_attribute.to_csv('test-attribute.csv', index=False)

# 输出结果以验证
print("三元组表:", triple_table)
print("属性表:", attribute_table)
print("垂直表:", vertical_table)
print("全索引表 SOP:", full_sop_index_table)
print("全索引表 POS:", full_pos_index_table)
print("全索引表 OPS:", full_ops_index_table)
print("全索引表 OSP:", full_osp_index_table)