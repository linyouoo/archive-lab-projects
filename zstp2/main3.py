# main_fixed.py
import json
import numpy as np
import os
import random
from tqdm import tqdm
from collections import defaultdict
import re


# ==================== 核心改进：大规模真实数据生成 ====================
class RealDataGenerator:
    """生成真实的、大规模的训练数据"""

    @staticmethod
    def generate_large_dataset(num_samples=10000):
        """生成大规模、高质量的训练数据"""
        print(f"正在生成 {num_samples} 条高质量训练数据...")

        # 真实的人名库
        surnames = ['李', '王', '张', '刘', '陈', '杨', '赵', '黄', '周', '吴',
                    '徐', '孙', '马', '朱', '胡', '林', '郭', '何', '高', '罗']
        given_names = ['伟', '芳', '娜', '秀英', '敏', '静', '丽', '强', '磊', '军',
                       '洋', '勇', '艳', '杰', '娟', '涛', '明', '超', '秀兰', '霞']

        # 真实的公司名库
        companies = ['阿里巴巴集团', '腾讯科技', '百度公司', '华为技术', '小米科技',
                     '字节跳动', '京东集团', '拼多多', '美团', '网易',
                     '中兴通讯', '中国移动', '中国电信', '工商银行', '建设银行',
                     '农业银行', '中国银行', '招商银行', '平安保险', '中国人寿',
                     '清华大学', '北京大学', '复旦大学', '上海交通大学', '浙江大学',
                     '南京大学', '武汉大学', '华中科技大学', '中山大学', '四川大学']

        # 真实的地名库
        addresses = ['北京市', '上海市', '广州市', '深圳市', '杭州市',
                     '南京市', '武汉市', '成都市', '西安市', '重庆市',
                     '天津市', '苏州市', '宁波市', '厦门市', '青岛市',
                     '大连市', '沈阳市', '哈尔滨市', '长春市', '石家庄市']

        # 职位名称
        positions = ['工程师', '经理', '总监', '教授', '研究员',
                     '分析师', '顾问', '专家', '主管', '专员']

        data = []

        # 进度条
        pbar = tqdm(total=num_samples, desc="生成数据")

        for _ in range(num_samples):
            # 随机选择实体数量（1-4个）
            num_entities = random.randint(1, 4)
            entities = []
            text_parts = []
            current_pos = 0

            # 创建实体
            for _ in range(num_entities):
                # 随机选择实体类型
                entity_type = random.choice(['name', 'company', 'address'])

                if entity_type == 'name':
                    name = random.choice(surnames) + random.choice(given_names)
                    entities.append(('name', name))
                    text_parts.append(f"{name}")

                elif entity_type == 'company':
                    company = random.choice(companies)
                    entities.append(('company', company))
                    text_parts.append(f"{company}")

                elif entity_type == 'address':
                    address = random.choice(addresses)
                    entities.append(('address', address))
                    text_parts.append(f"{address}")

                # 添加连接词
                if random.random() > 0.5:
                    connectors = ['的', '在', '和', '与', '以及', '及']
                    text_parts.append(random.choice(connectors))

            # 构建完整文本
            text = ''.join(text_parts)

            # 创建标注
            label_dict = {}
            current_pos = 0

            for entity_type, entity_text in entities:
                # 查找实体在文本中的位置
                if entity_text in text:
                    start = text.find(entity_text, current_pos)
                    if start != -1:
                        end = start + len(entity_text) - 1

                        if entity_type not in label_dict:
                            label_dict[entity_type] = {}

                        if entity_text not in label_dict[entity_type]:
                            label_dict[entity_type][entity_text] = []

                        label_dict[entity_type][entity_text].append([start, end])
                        current_pos = end + 1

            # 添加一些上下文
            contexts = [
                f"{text}是非常重要的。",
                f"据报道，{text}。",
                f"最近，{text}引起了广泛关注。",
                f"专家表示，{text}。",
                f"关于{text}的讨论越来越多。"
            ]

            final_text = random.choice(contexts)

            # 调整标注位置
            for entity_type in label_dict:
                for entity_text in list(label_dict[entity_type].keys()):
                    new_start = final_text.find(entity_text)
                    if new_start != -1:
                        new_end = new_start + len(entity_text) - 1
                        label_dict[entity_type][entity_text] = [[new_start, new_end]]

            data.append({
                "text": final_text,
                "label": label_dict
            })

            pbar.update(1)

        pbar.close()

        # 保存数据
        os.makedirs('./data/large_real', exist_ok=True)

        # 分割训练集和验证集
        split_idx = int(0.8 * len(data))
        train_data = data[:split_idx]
        val_data = data[split_idx:]

        # 保存训练集
        with open('./data/large_real/train.json', 'w', encoding='utf-8') as f:
            for item in train_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

        # 保存验证集
        with open('./data/large_real/val.json', 'w', encoding='utf-8') as f:
            for item in val_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

        print(f"✅ 数据生成完成:")
        print(f"  训练集: {len(train_data)} 条")
        print(f"  验证集: {len(val_data)} 条")

        return len(train_data), len(val_data)


# ==================== 修复版HMM模型 ====================
class FixedHMM:
    """修复版HMM模型，解决标签扩散问题"""

    def __init__(self, tag2idx):
        self.tag2idx = tag2idx
        self.idx2tag = {v: k for k, v in tag2idx.items()}
        self.n_tag = len(tag2idx)
        self.n_char = 65535

        # 概率矩阵
        self.A = np.zeros((self.n_tag, self.n_tag))
        self.B = np.zeros((self.n_tag, self.n_char))
        self.pi = np.zeros(self.n_tag)

        # 平滑参数
        self.smoothing = 1e-10

        # 字符类型特征
        self.init_char_features()

    def init_char_features(self):
        """初始化字符特征"""
        self.common_surnames = set(['李', '王', '张', '刘', '陈', '杨', '赵', '黄', '周', '吴'])
        self.common_company_words = set(['公司', '集团', '科技', '银行', '大学', '学院', '医院'])
        self.digits = set('0123456789')
        self.punctuation = set('，。！？；：""''（）【】《》、')

    def get_char_type(self, char):
        """获取字符类型"""
        if char in self.common_surnames:
            return 'surname'
        elif '\u4e00' <= char <= '\u9fff':
            return 'chinese'
        elif 'A' <= char <= 'Z' or 'a' <= char <= 'z':
            return 'english'
        elif char in self.digits:
            return 'digit'
        elif char in self.punctuation:
            return 'punctuation'
        else:
            return 'other'

    def train(self, train_data):
        """训练模型，加入特征约束"""
        print("训练修复版HMM模型...")

        # 第一阶段：正常统计
        for texts, labels in tqdm(train_data, desc="统计频次"):
            for j in range(len(texts)):
                char = texts[j]
                tag = labels[j]

                char_code = ord(char)
                if char_code < self.n_char:
                    self.B[self.tag2idx[tag]][char_code] += 1

                if j == 0:
                    self.pi[self.tag2idx[tag]] += 1
                else:
                    pre_tag = labels[j - 1]
                    self.A[self.tag2idx[pre_tag]][self.tag2idx[tag]] += 1

        # 第二阶段：基于特征调整概率
        print("基于特征调整概率矩阵...")

        # 对数字和标点符号，增加其O标签的概率
        for char_code in range(min(1000, self.n_char)):
            char = chr(char_code)
            char_type = self.get_char_type(char)

            if char_type in ['digit', 'punctuation']:
                # 增加这些字符在O标签下的概率
                self.B[self.tag2idx['O']][char_code] += 100.0
                # 减少在实体标签下的概率
                for tag, idx in self.tag2idx.items():
                    if tag != 'O':
                        self.B[idx][char_code] = max(0.1, self.B[idx][char_code] * 0.1)

        # 对常见姓氏，增加其在name标签下的概率
        for surname in self.common_surnames:
            char_code = ord(surname)
            if char_code < self.n_char:
                for tag, idx in self.tag2idx.items():
                    if tag.startswith('B-name'):
                        self.B[idx][char_code] += 50.0

        # 归一化
        self._normalize()

        print("训练完成！")

    def _normalize(self):
        """归一化概率矩阵"""
        # A矩阵
        self.A = self.A + self.smoothing
        row_sums = self.A.sum(axis=1, keepdims=True)
        self.A = np.log(self.A) - np.log(row_sums)

        # B矩阵
        self.B = self.B + self.smoothing
        row_sums = self.B.sum(axis=1, keepdims=True)
        self.B = np.log(self.B) - np.log(row_sums)

        # pi向量
        self.pi = self.pi + self.smoothing
        self.pi = np.log(self.pi) - np.log(self.pi.sum())

    def viterbi_decode_with_constraints(self, text):
        """带约束的维特比解码"""
        n = len(text)

        # 初始化
        delta = self.pi + self.B[:, ord(text[0])]
        psi = np.zeros((n, self.n_tag), dtype=int)

        # 第一个字符的约束
        first_char_type = self.get_char_type(text[0])
        if first_char_type in ['digit', 'punctuation']:
            delta[self.tag2idx['O']] += 5.0  # 偏向O标签

        # 递推
        for t in range(1, n):
            char = text[t]
            char_type = self.get_char_type(char)

            temp = delta.reshape(-1, 1) + self.A
            delta = np.max(temp, axis=0) + self.B[:, ord(char)]

            # 特征约束
            if char_type == 'digit':
                # 数字不能是name
                for tag, idx in self.tag2idx.items():
                    if tag.startswith(('B-name', 'I-name')):
                        delta[idx] -= 20.0

            elif char_type == 'punctuation':
                # 标点符号只能是O
                for tag, idx in self.tag2idx.items():
                    if tag != 'O':
                        delta[idx] -= 15.0

            elif char_type == 'surname' and t < n - 1:
                # 姓氏后面可能跟名字
                next_char = text[t + 1]
                if self.get_char_type(next_char) == 'chinese':
                    for tag, idx in self.tag2idx.items():
                        if tag.startswith('B-name'):
                            delta[idx] += 3.0

            psi[t] = np.argmax(temp, axis=0)

        # 回溯
        states = np.zeros(n, dtype=int)
        states[-1] = np.argmax(delta)

        for t in range(n - 2, -1, -1):
            states[t] = psi[t + 1][states[t + 1]]

        # 转换为标签
        result = [self.idx2tag[state] for state in states]

        # 后处理
        result = self.post_process(text, result)

        return result

    def post_process(self, text, tags):
        """后处理：修正明显的错误"""
        n = len(text)
        corrected = tags.copy()

        # 规则1：修正孤立的I标签
        for i in range(n):
            if tags[i].startswith('I-'):
                entity_type = tags[i][2:]
                # 检查前面是否有对应的B标签
                has_before = False
                for j in range(max(0, i - 5), i):
                    if tags[j] == f'B-{entity_type}':
                        has_before = True
                        break

                if not has_before:
                    corrected[i] = 'O'

        # 规则2：修正单字实体（除非是常见姓氏）
        for i in range(n):
            if corrected[i].startswith('B-'):
                entity_type = corrected[i][2:]
                # 检查是否真的是单字
                if i == n - 1 or corrected[i + 1] != f'I-{entity_type}':
                    char = text[i]
                    # 如果是常见姓氏，保留为name
                    if entity_type == 'name' and char in self.common_surnames:
                        pass  # 保留
                    else:
                        corrected[i] = 'O'

        # 规则3：修正数字和标点
        for i in range(n):
            char = text[i]
            if self.get_char_type(char) in ['digit', 'punctuation']:
                corrected[i] = 'O'

        return corrected

    def predict(self, text):
        """预测并展示结果"""
        tags = self.viterbi_decode_with_constraints(text)

        print("\n" + "=" * 60)
        print("修复版HMM识别结果:")
        print("=" * 60)

        # 彩色输出
        color_map = {
            'B-name': '\033[91m', 'I-name': '\033[91m',
            'B-company': '\033[92m', 'I-company': '\033[92m',
            'B-address': '\033[93m', 'I-address': '\033[93m',
            'O': '\033[0m'
        }
        reset = '\033[0m'

        for i, (char, tag) in enumerate(zip(text, tags)):
            color = color_map.get(tag, '\033[0m')
            if tag != 'O':
                entity_type = tag[2:] if len(tag) > 2 else ''
                print(f"{color}{char}({entity_type}){reset}", end="")
            else:
                print(f"{color}{char}{reset}", end="")

            if (i + 1) % 40 == 0:
                print()

        print("\n" + "=" * 60)

        # 提取实体
        entities = self.extract_entities(text, tags)
        if entities:
            print("\n提取的实体:")
            for entity_type, entity_list in entities.items():
                if entity_list:
                    print(f"  {entity_type}: {', '.join(entity_list)}")

        return tags

    def extract_entities(self, text, tags):
        """提取实体"""
        entities = defaultdict(list)
        current_entity = ""
        current_type = ""

        for i, tag in enumerate(tags):
            if tag.startswith('B-'):
                if current_entity:
                    entities[current_type].append(current_entity)
                current_type = tag[2:]
                current_entity = text[i]

            elif tag.startswith('I-'):
                if current_entity and tag[2:] == current_type:
                    current_entity += text[i]

            elif tag == 'O':
                if current_entity:
                    entities[current_type].append(current_entity)
                    current_entity = ""
                    current_type = ""

        if current_entity:
            entities[current_type].append(current_entity)

        return dict(entities)

    def evaluate(self, test_data):
        """评估模型性能"""
        correct = 0
        total = 0

        for texts, true_labels in tqdm(test_data, desc="评估"):
            pred_labels = self.viterbi_decode_with_constraints(''.join(texts))

            for true, pred in zip(true_labels, pred_labels):
                total += 1
                if true == pred:
                    correct += 1

        return correct / total if total > 0 else 0


# ==================== 数据加载函数 ====================
def load_data(file_path):
    """加载数据"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def create_tag_mapping(data):
    """创建标签映射"""
    n_classes = []
    for item in data:
        for entity_type in item['label'].keys():
            if entity_type not in n_classes:
                n_classes.append(entity_type)

    tag2idx = defaultdict()
    tag2idx['O'] = 0
    count = 1
    for n_class in n_classes:
        tag2idx['B-' + n_class] = count
        count += 1
        tag2idx['I-' + n_class] = count
        count += 1

    return tag2idx


def process_data(file_path):
    """处理数据为模型格式"""
    json_data = load_data(file_path)

    data = []
    for item in json_data:
        text = item['text']
        label = ['O'] * len(text)

        for entity_type in item['label']:
            for entity_text, positions in item['label'][entity_type].items():
                for start, end in positions:
                    if start < len(label):
                        label[start] = 'B-' + entity_type
                        if end > start and end < len(label):
                            label[start + 1:end + 1] = ['I-' + entity_type] * (end - start)

        texts = list(text)
        if len(texts) == len(label):
            data.append([texts, label])

    return data


# ==================== 主程序 ====================
def main():
    print("=" * 70)
    print("HMM命名实体识别系统（修复版）")
    print("=" * 70)

    # 1. 生成大规模真实数据
    train_size, val_size = RealDataGenerator.generate_large_dataset(num_samples=5000)

    # 2. 加载数据
    print("\n加载数据...")
    train_data_raw = load_data('./data/large_real/train.json')
    val_data_raw = load_data('./data/large_real/val.json')

    # 3. 创建标签映射
    tag2idx = create_tag_mapping(train_data_raw)
    print(f"标签映射: {dict(tag2idx)}")

    # 4. 处理数据
    train_processed = process_data('./data/large_real/train.json')
    val_processed = process_data('./data/large_real/val.json')

    print(f"训练集: {len(train_processed)} 条")
    print(f"验证集: {len(val_processed)} 条")

    # 5. 训练模型
    print("\n训练模型...")
    model = FixedHMM(tag2idx)
    model.train(train_processed)

    # 6. 测试
    print("\n" + "=" * 70)
    print("测试修复效果")
    print("=" * 70)

    test_cases = [
        "浙商银行企业信贷部叶老桂博士则从另一个角度对五道门槛进行了解读。叶老桂认为，对目前国内商业银行而言，",
        "清华大学人工智能研究院李华教授在2023年国际学术会议上发表重要演讲，华为公司技术总监王明参与讨论，会议地点设在北京国家会议中心。",
        "阿里巴巴的马云和腾讯的马化腾在上海参加了数字经济发展论坛，京东的刘强东也通过视频连线发表了讲话。"
    ]

    for i, text in enumerate(test_cases, 1):
        print(f"\n测试 {i}: {text[:50]}...")
        model.predict(text)

    # 7. 评估
    print("\n" + "=" * 70)
    print("模型评估")
    print("=" * 70)

    accuracy = model.evaluate(val_processed)
    print(f"验证集准确率: {accuracy:.4f}")

    # 8. 交互测试
    print("\n" + "=" * 70)
    print("交互测试 (输入'quit'退出)")
    print("=" * 70)

    while True:
        user_input = input("\n输入文本: ").strip()
        if user_input.lower() in ['quit', 'exit', 'q']:
            break
        if user_input:
            model.predict(user_input)

    print("\n程序结束")


if __name__ == "__main__":
    main()