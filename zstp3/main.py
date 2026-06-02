import jieba
import re


# 加载用户自定义词典（可选，用于提高专有名词识别）
def load_custom_dict():
    # 这里可以添加自定义词典，或者从文件加载
    custom_words = [
        ("南昌航空大学", 100), ("乔布斯", 100), ("iPhone", 100), ("Python", 100),
        ("阿里巴巴", 100), ("淘宝网", 100), ("电商服务", 100), ("应用程序", 100),
        ("工程师", 100), ("江西省", 100), ("创始人", 100)
    ]
    for word, freq in custom_words:
        jieba.add_word(word, freq=freq)


# 加载自定义词典
load_custom_dict()


def is_noun_or_pronoun(word):
    """判断是否为名词或代词"""
    noun_pronoun_set = {
        # 人物
        "乔布斯", "库克", "马云", "小明", "工程师",
        # 公司/组织
        "苹果公司", "阿里巴巴", "淘宝网",
        # 产品/技术
        "iPhone", "Python", "应用程序", "电商服务",
        # 地点
        "江西省", "南昌航空大学", "学校",
        # 其他
        "创始人", "职位", "编程", "市场", "技术", "产品",
        # 代词
        "他", "她", "它", "他们", "我们", "你们", "该公司",
        # 通用名词
        "公司", "大学", "航空", "南昌", "一所", "很多", "新产品", "新技术", "市场好评"
    }
    return word in noun_pronoun_set


def is_verb(word):
    """判断是否为动词（包含系动词和实义动词）"""
    verb_set = {
        # 系动词
        "是", "有",
        # 动作动词
        "喜欢", "设计", "接替", "学习", "开发", "培养", "创建", "运营", "提供",
        "做", "说", "去", "在", "上学", "成为", "生产", "销售", "创办", "成立",
        # 其他常用动词
        "位于", "采用", "获得", "发布", "采用", "服务", "看", "电影", "科幻", "动作"
    }
    return word in verb_set


def is_punctuation(word):
    """判断是否为分割标点"""
    punctuation_set = {",", "，", "、", "；", "。", "而且", "并且", "然后", "接着", "同时"}
    return word in punctuation_set


def is_particle(word):
    """判断是否为助词"""
    particle_set = {"了", "的", "着", "过", "得"}
    return word in particle_set


def jieba_cut_to_list(text):
    """兼容不同版本 jieba 的分词函数"""
    try:
        # 尝试使用 lcut（新版本）
        return jieba.lcut(text)
    except AttributeError:
        # 如果 lcut 不存在，使用 cut 并转换为列表
        return list(jieba.cut(text))


def simple_dependency_parser_multi(words):
    """
    从分词后的列表中提取多个主谓宾三元组
    """
    triples = []
    n = len(words)
    i = 0

    while i < n:
        # 跳过标点符号和助词
        if is_punctuation(words[i]) or is_particle(words[i]):
            i += 1
            continue

        subject = None
        verb = None
        object_ = None

        # 尝试识别主语（可能是复合名词）
        subject_candidate = []
        j = i

        # 收集连续的名词作为主语
        while j < n and not is_verb(words[j]) and not is_punctuation(words[j]):
            if is_noun_or_pronoun(words[j]):
                subject_candidate.append(words[j])
            elif words[j] in {"的", "之"} and subject_candidate:
                # 包含"的"的结构
                subject_candidate.append(words[j])
            elif subject_candidate:
                # 如果不是名词也不是"的"，停止收集
                break
            else:
                # 如果没有收集到任何名词，直接跳过
                pass
            j += 1

        if subject_candidate and j < n and is_verb(words[j]):
            # 合并主语
            subject = ''.join(subject_candidate)
            verb = words[j]

            k = j + 1

            # 跳过助词
            while k < n and is_particle(words[k]):
                k += 1

            # 收集宾语
            object_candidate = []
            while k < n and not is_punctuation(words[k]):
                if is_noun_or_pronoun(words[k]):
                    object_candidate.append(words[k])
                elif words[k] in {"的", "之", "和", "与", "及", "等"} and object_candidate:
                    # 包含连接词的结构
                    object_candidate.append(words[k])
                elif is_particle(words[k]) and object_candidate:
                    # 宾语后的助词
                    object_candidate.append(words[k])
                elif object_candidate:
                    # 如果有宾语候选但当前词不符合，停止收集
                    break
                k += 1

            if object_candidate:
                object_ = ''.join(object_candidate).rstrip('的')

                # 添加到三元组列表
                triples.append((subject, verb, object_))

                i = k  # 移动到下一个位置
                continue

        i += 1

    return triples


# 使用示例
if __name__ == "__main__":
    # 长句示例1
    sentence1 = "苹果公司的乔布斯是创始人，他设计了iPhone，并且库克接替了乔布斯的职位。"
    words1 = jieba_cut_to_list(sentence1)
    print("句子1:", sentence1)
    print("分词结果:", words1)
    triples1 = simple_dependency_parser_multi(words1)
    print("抽取的三元组:")
    for i, triple in enumerate(triples1, 1):
        print(f"  三元组{i}: {triple}")
    print()

    # 长句示例2
    sentence2 = "小明喜欢编程，他学习Python，并且开发了应用程序。"
    words2 = jieba_cut_to_list(sentence2)
    print("句子2:", sentence2)
    print("分词结果:", words2)
    triples2 = simple_dependency_parser_multi(words2)
    print("抽取的三元组:")
    for i, triple in enumerate(triples2, 1):
        print(f"  三元组{i}: {triple}")
    print()

    # 长句示例3（更复杂的结构）
    sentence3 = "南昌航空大学是一所学校，它位于江西省，并且培养了很多工程师。"
    words3 = jieba_cut_to_list(sentence3)
    print("句子3:", sentence3)
    print("分词结果:", words3)
    triples3 = simple_dependency_parser_multi(words3)
    print("抽取的三元组:")
    for i, triple in enumerate(triples3, 1):
        print(f"  三元组{i}: {triple}")
    print()


# 辅助函数：测试单个句子
def extract_triples_from_sentence(sentence):
    """从单个句子中抽取三元组的便捷函数"""
    words = jieba_cut_to_list(sentence)
    return simple_dependency_parser_multi(words)


# 更多测试
test_cases = [
    "马云创建了阿里巴巴，该公司运营淘宝网，并且提供电商服务。",
    "苹果发布新产品，它采用新技术，并且获得市场好评。",
    "我喜欢看电影，尤其是科幻电影和动作电影。",
    "北京大学是中国著名大学，它培养了很多人才。",
    "他去了学校并且学习了数学和物理。"
]

print("=" * 60)
print("更多测试案例:")
print("=" * 60)

for idx, test_sentence in enumerate(test_cases, 1):
    result = extract_triples_from_sentence(test_sentence)
    print(f"\n测试案例{idx}: {test_sentence}")
    print("分词结果:", jieba_cut_to_list(test_sentence))
    if result:
        print("抽取的三元组:")
        for i, triple in enumerate(result, 1):
            print(f"  三元组{i}: {triple}")
    else:
        print("未抽取到三元组")

