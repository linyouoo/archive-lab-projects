import json
import re


# 读取 JSON 文件
def read_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


# 增强的关系抽取函数（支持10种以上关系）
def extract_relations(sentence):
    # 定义10种不同的关系模式
    patterns = [
        # 关系类型1: 喜欢/爱
        (r'(\w+)喜欢(\w+)', ('subject', '喜欢', 'object')),
        (r'(\w+)爱(\w+)', ('subject', '爱', 'object')),

        # 关系类型2: 是/属于
        (r'(\w+)是(\w+)', ('subject', '是', 'object')),
        (r'(\w+)属于(\w+)', ('subject', '属于', 'object')),

        # 关系类型3: 做/从事
        (r'(\w+)教(\w+)', ('subject', '教', 'object')),
        (r'(\w+)写(\w+)', ('subject', '写', 'object')),

        # 关系类型4: 吃/喝
        (r'(\w+)吃(\w+)', ('subject', '吃', 'object')),
        (r'(\w+)喝(\w+)', ('subject', '喝', 'object')),

        # 关系类型5: 买/卖
        (r'(\w+)买(\w+)', ('subject', '买', 'object')),
        (r'(\w+)卖(\w+)', ('subject', '卖', 'object')),

        # 关系类型6: 住/在
        (r'(\w+)住在(\w+)', ('subject', '住在', 'object')),
        (r'(\w+)在(\w+)', ('subject', '在', 'object')),

        # 关系类型7: 认识/知道
        (r'(\w+)认识(\w+)', ('subject', '认识', 'object')),
        (r'(\w+)知道(\w+)', ('subject', '知道', 'object')),

        # 关系类型8: 追/跟随
        (r'(\w+)追(\w+)', ('subject', '追', 'object')),
        (r'(\w+)跟随(\w+)', ('subject', '跟随', 'object')),

        # 关系类型9: 雇佣/聘用
        (r'(\w+)雇佣(\w+)', ('subject', '雇佣', 'object')),
        (r'(\w+)聘用(\w+)', ('subject', '聘用', 'object')),

        # 关系类型10: 照亮/照射
        (r'(\w+)照亮(\w+)', ('subject', '照亮', 'object')),
        (r'(\w+)照射(\w+)', ('subject', '照射', 'object')),

        # 关系类型11: 飞过/经过
        (r'(\w+)飞过(\w+)', ('subject', '飞过', 'object')),
        (r'(\w+)经过(\w+)', ('subject', '经过', 'object'))
    ]

    relations = []
    # 移除标点符号以便更好地匹配
    clean_sentence = sentence.strip('。！？，；')

    for pattern, relation_tuple in patterns:
        match = re.search(pattern, clean_sentence)
        if match:
            # 提取主语和宾语，关系从元组中获取
            subject = match.group(1)
            object_ = match.group(2)
            relation_type = relation_tuple[1]
            relations.append((subject, relation_type, object_))

    return relations


# 统计不同关系的数量
def count_relation_types(relations):
    relation_types = set()
    for rel in relations:
        relation_types.add(rel[1])
    return len(relation_types), relation_types


# 主函数
def main(file_path):
    data = read_json(file_path)
    all_relations = []

    print("=" * 50)
    print("句子关系抽取结果：")
    print("=" * 50)

    for i, entry in enumerate(data, 1):
        print(f"\n句子 {i}: {entry['text']}")
        relations = extract_relations(entry['text'])

        if relations:
            for rel in relations:
                print(f"  → {rel[0]} - {rel[1]} - {rel[2]}")
                all_relations.append(rel)
        else:
            print(f"  → 未识别到关系")

    print("\n" + "=" * 50)
    print("抽取统计：")
    print("=" * 50)

    total_sentences = len(data)
    total_relations = len(all_relations)
    unique_relation_count, unique_relations = count_relation_types(all_relations)

    print(f"总句子数: {total_sentences}")
    print(f"总关系数: {total_relations}")
    print(f"不同关系类型数: {unique_relation_count}")
    print(f"关系类型列表: {', '.join(unique_relations)}")

    # 输出所有关系
    print(f"\n所有抽取的关系:")
    print("-" * 40)
    for i, rel in enumerate(all_relations, 1):
        print(f"{i:2d}. {rel[0]:<5} - {rel[1]:<5} - {rel[2]}")


if __name__ == "__main__":
    file_path = 'test1.json'
    main(file_path)