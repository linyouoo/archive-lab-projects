# main.py
import json
import numpy as np
import re
from tqdm import tqdm
from collections import defaultdict


#创建数据集
def create_dataset_if_not_exists():
    if not os.path.exists('./data/cluener_public/train.json'):
        os.makedirs('./data/cluener_public', exist_ok=True)

        # 创建示例数据集
        train_data = [
            {
                "text": "浙商银行企业信贷部叶老桂博士则从另一个角度对五道门槛进行了解读。叶老桂认为，对目前国内商业银行而言，",
                "label": {"name": {"叶老桂": [[9, 11]]}, "company": {"浙商银行": [[0, 3]]}}},
            {"text": "北京清华大学人工智能学院的李华教授在华为公司进行技术交流。",
             "label": {"name": {"李华": [[12, 13]]}, "company": {"清华大学": [[0, 4]], "华为公司": [[18, 21]]}}},
            {"text": "上海浦东发展银行的张明经理参加了在深圳腾讯科技举办的会议。",
             "label": {"name": {"张明": [[8, 9]]}, "company": {"上海浦东发展银行": [[0, 7]], "腾讯科技": [[20, 23]]},
                       "address": {"上海": [[0, 1]], "深圳": [[17, 18]]}}},
            {"text": "微软公司的CEO萨提亚·纳德拉近日访问了北京字节跳动科技有限公司。",
             "label": {"name": {"萨提亚·纳德拉": [[8, 14]]}, "company": {"微软公司": [[0, 4]], "字节跳动": [[22, 25]]},
                       "address": {"北京": [[20, 21]]}}},
            {"text": "阿里巴巴集团创始人马云在杭州发表了关于数字经济的演讲。",
             "label": {"name": {"马云": [[10, 11]]}, "company": {"阿里巴巴集团": [[0, 6]]},
                       "address": {"杭州": [[14, 15]]}}},
            {"text": "百度的李彦宏和腾讯的马化腾出席了在北京举行的互联网大会。",
             "label": {"name": {"李彦宏": [[3, 5]], "马化腾": [[10, 12]]},
                       "company": {"百度": [[0, 2]], "腾讯": [[7, 8]]},
                       "address": {"北京": [[18, 19]]}}},
            {"text": "京东集团的刘强东在美国斯坦福大学进行了主题分享。",
             "label": {"name": {"刘强东": [[5, 7]]}, "company": {"京东集团": [[0, 4]], "斯坦福大学": [[13, 17]]},
                       "address": {"美国": [[10, 11]]}}},
            {"text": "小米科技的雷军宣布将在武汉建立新的研发中心。",
             "label": {"name": {"雷军": [[5, 6]]}, "company": {"小米科技": [[0, 4]]}, "address": {"武汉": [[13, 14]]}}},
            {"text": "拼多多的黄峥在上海总部召开了年度战略会议。",
             "label": {"name": {"黄峥": [[4, 5]]}, "company": {"拼多多": [[0, 3]]}, "address": {"上海": [[7, 8]]}}},
            {"text": "美团的王兴在成都宣布了新的外卖业务扩展计划。",
             "label": {"name": {"王兴": [[3, 4]]}, "company": {"美团": [[0, 2]]}, "address": {"成都": [[7, 8]]}}}
        ]

        # 保存训练集
        with open('./data/cluener_public/train.json', 'w', encoding='utf-8') as f:
            for data in train_data:
                f.write(json.dumps(data, ensure_ascii=False) + '\n')

        # 创建验证集
        dev_data = [
            {"text": "字节跳动的张一鸣在北京的会议上分享了人工智能的发展趋势。",
             "label": {"name": {"张一鸣": [[4, 6]]}, "company": {"字节跳动": [[0, 3]]},
                       "address": {"北京": [[9, 10]]}}},
            {"text": "网易的丁磊在广州游戏开发者大会上发表了讲话。",
             "label": {"name": {"丁磊": [[3, 4]]}, "company": {"网易": [[0, 2]]}, "address": {"广州": [[6, 7]]}}},
            {"text": "华为的任正非在深圳总部接受了媒体的采访。",
             "label": {"name": {"任正非": [[3, 5]]}, "company": {"华为": [[0, 2]]}, "address": {"深圳": [[8, 9]]}}},
            {"text": "比亚迪的王传福在西安新能源汽车论坛上发言。",
             "label": {"name": {"王传福": [[4, 6]]}, "company": {"比亚迪": [[0, 3]]}, "address": {"西安": [[9, 10]]}}},
            {"text": "特斯拉的马斯克宣布将在上海建设新的超级工厂。",
             "label": {"name": {"马斯克": [[4, 6]]}, "company": {"特斯拉": [[0, 3]]}, "address": {"上海": [[13, 14]]}}}
        ]

        with open('./data/cluener_public/dev.json', 'w', encoding='utf-8') as f:
            for data in dev_data:
                f.write(json.dumps(data, ensure_ascii=False) + '\n')

        print("数据集创建完成！")


# 读取json数据
def load_json_data(file_path):
    json_data = []
    with open(file_path, 'r', encoding='utf-8') as fp:
        for line in fp:
            json_data.append(json.loads(line.strip()))
    return json_data


# 统计类别并创建tag2idx
def create_tag_mapping(json_data):
    n_classes = []
    for data in json_data:
        for entity_type in data['label'].keys():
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


# 数据预处理函数
def data_process(path):
    json_data = load_json_data(path)

    data = []
    for item in json_data:
        text = item['text']
        # 将标签全初始化为'O'
        label = ['O'] * len(text)

        # 遍历所有实体类型
        for entity_type in item['label']:
            # 遍历该类型下的所有实体
            for entity_name, positions in item['label'][entity_type].items():
                # 遍历每个实体的所有出现位置
                for position in positions:
                    start, end = position
                    # 设置B标签和I标签
                    label[start] = 'B-' + entity_type
                    if end > start:
                        label[start + 1: end + 1] = ['I-' + entity_type] * (end - start)

        # 字符级分割
        texts = list(text)

        # 将文本和标签编成一个列表添加到返回数据中
        data.append([texts, label])

    return data


class EnhancedHMM:
    def __init__(self, tag2idx):
        self.tag2idx = tag2idx
        self.n_tag = len(self.tag2idx)
        self.n_char = 65535  # Unicode编码范围
        self.epsilon = 1e-100
        self.idx2tag = {v: k for k, v in self.tag2idx.items()}

        # 初始化概率矩阵
        self.A = np.zeros((self.n_tag, self.n_tag))  # 转移概率
        self.B = np.zeros((self.n_tag, self.n_char))  # 发射概率
        self.pi = np.zeros(self.n_tag)  # 初始概率

        # 添加平滑处理
        self.smoothing = 1e-5

    def train(self, train_data):
        print('开始训练HMM模型...')

        # 统计频次
        for texts, labels in tqdm(train_data, desc="处理训练数据"):
            for j in range(len(texts)):
                cur_char = texts[j]
                cur_tag = labels[j]

                # 发射概率统计（添加平滑）
                self.B[self.tag2idx[cur_tag]][ord(cur_char)] += 1

                if j == 0:
                    # 初始概率统计
                    self.pi[self.tag2idx[cur_tag]] += 1
                else:
                    # 转移概率统计
                    pre_tag = labels[j - 1]
                    self.A[self.tag2idx[pre_tag]][self.tag2idx[cur_tag]] += 1

        # 添加平滑并归一化（使用对数概率防止下溢）
        self._normalize_matrices()

        # 保存参数
        self._save_parameters()
        print('训练完成！')

    def _normalize_matrices(self):
        """归一化概率矩阵"""
        # A矩阵归一化（转移概率）
        self.A = self.A + self.smoothing  # 添加平滑
        row_sums = self.A.sum(axis=1, keepdims=True)
        self.A = np.log(self.A) - np.log(row_sums)

        # B矩阵归一化（发射概率）
        self.B = self.B + self.smoothing
        row_sums = self.B.sum(axis=1, keepdims=True)
        self.B = np.log(self.B) - np.log(row_sums)

        # pi向量归一化（初始概率）
        self.pi = self.pi + self.smoothing
        self.pi = np.log(self.pi) - np.log(self.pi.sum())

    def _save_parameters(self):
        """保存模型参数"""
        np.savetxt('./A.txt', self.A)
        np.savetxt('./B.txt', self.B)
        np.savetxt('./pi.txt', self.pi)

    def load_parameters(self, A_path='./A.txt', B_path='./B.txt', pi_path='./pi.txt'):
        """加载模型参数"""
        self.A = np.loadtxt(A_path)
        self.B = np.loadtxt(B_path)
        self.pi = np.loadtxt(pi_path)

    def viterbi_decode(self, text):
        """维特比算法解码"""
        n = len(text)

        # 初始化
        delta = self.pi + self.B[:, ord(text[0])]
        psi = np.zeros((n, self.n_tag), dtype=int)

        # 递推
        for t in range(1, n):
            temp = delta.reshape(-1, 1) + self.A
            delta = np.max(temp, axis=0) + self.B[:, ord(text[t])]
            psi[t] = np.argmax(temp, axis=0)

        # 回溯
        states = np.zeros(n, dtype=int)
        states[-1] = np.argmax(delta)

        for t in range(n - 2, -1, -1):
            states[t] = psi[t + 1][states[t + 1]]

        # 转换为标签
        result = [self.idx2tag[state] for state in states]
        return result

    def predict(self, text):
        """预测并展示结果"""
        if not text:
            print("输入文本为空！")
            return

        tags = self.viterbi_decode(text)

        print("\n" + "=" * 60)
        print("HMM命名实体识别结果:")
        print("=" * 60)

        for i, (char, tag) in enumerate(zip(text, tags)):
            if tag != 'O':
                print(f"{char}({tag})", end="")
            else:
                print(char, end="")

            # 美观的换行
            if (i + 1) % 30 == 0:
                print()

        print("\n" + "=" * 60)

        # 提取实体
        entities = self.extract_entities(text, tags)
        print("\n提取的实体:")
        for entity_type, entity_list in entities.items():
            if entity_list:
                print(f"  {entity_type}: {', '.join(entity_list)}")

    def extract_entities(self, text, tags):
        """从标签序列中提取实体"""
        entities = defaultdict(list)
        current_entity = ""
        current_type = ""

        for i, tag in enumerate(tags):
            if tag.startswith('B-'):
                # 如果之前有实体，先保存
                if current_entity:
                    entities[current_type].append(current_entity)

                # 开始新实体
                current_type = tag[2:]
                current_entity = text[i]

            elif tag.startswith('I-'):
                # 继续当前实体
                if current_entity and tag[2:] == current_type:
                    current_entity += text[i]
                else:
                    # 非法的I标签，当作O处理
                    if current_entity:
                        entities[current_type].append(current_entity)
                        current_entity = ""
                        current_type = ""

            elif tag == 'O':
                # 实体结束
                if current_entity:
                    entities[current_type].append(current_entity)
                    current_entity = ""
                    current_type = ""

        # 处理最后一个实体
        if current_entity:
            entities[current_type].append(current_entity)

        return dict(entities)

    def evaluate(self, test_data):
        """评估模型性能"""
        correct = 0
        total = 0

        for texts, true_labels in test_data:
            pred_labels = self.viterbi_decode(''.join(texts))

            for true, pred in zip(true_labels, pred_labels):
                total += 1
                if true == pred:
                    correct += 1

        accuracy = correct / total if total > 0 else 0
        return accuracy


# 主程序
if __name__ == "__main__":
    import os

    # 创建数据集
    create_dataset_if_not_exists()

    # 加载数据
    print("加载数据...")
    json_data = load_json_data('./data/cluener_public/train.json')

    # 创建标签映射
    tag2idx = create_tag_mapping(json_data)
    print(f"标签映射: {tag2idx}")

    # 处理数据
    train_data = data_process('./data/cluener_public/train.json')
    valid_data = data_process('./data/cluener_public/dev.json')

    print(f'训练集样本数: {len(train_data)}')
    print(f'验证集样本数: {len(valid_data)}')

    # 训练模型
    model = EnhancedHMM(tag2idx)
    model.train(train_data)

    # 测试模型
    print("\n" + "=" * 60)
    print("测试: 原始文本")
    test_text1 = "浙商银行企业信贷部叶老桂博士则从另一个角度对五道门槛进行了解读。叶老桂认为，对目前国内商业银行而言，"
    model.predict(test_text1)

    print("\n" + "=" * 60)
    print("测试: 自定义文本")
    test_text2 = "清华大学人工智能研究院李华教授在2023年国际学术会议上发表重要演讲，华为公司技术总监王明参与讨论，会议地点设在北京国家会议中心。"
    model.predict(test_text2)

    print("\n" + "=" * 60)
    print("测试: 更多实体识别")
    test_text3 = "阿里巴巴的马云和腾讯的马化腾在上海参加了数字经济发展论坛，京东的刘强东也通过视频连线发表了讲话。"
    model.predict(test_text3)

    # 评估模型
    print("\n" + "=" * 60)
    print("模型评估:")
    accuracy = model.evaluate(valid_data)
    print(f"验证集准确率: {accuracy:.4f}")

    # 分析概率矩阵
    print("\n" + "=" * 60)
    print("模型参数分析:")
    print(f"状态转移矩阵A的形状: {model.A.shape}")
    print(f"发射概率矩阵B的形状: {model.B.shape}")
    print(f"初始概率向量π的形状: {model.pi.shape}")

    # 显示部分转移概率
    print("\n部分状态转移概率:")
    tags = ['O', 'B-name', 'I-name', 'B-company', 'I-company', 'B-address', 'I-address']
    for i, tag1 in enumerate(tags):
        if i < len(model.tag2idx):
            for j, tag2 in enumerate(tags):
                if j < len(model.tag2idx):
                    prob = np.exp(model.A[i, j])
                    if prob > 0.1:  # 只显示概率较大的转移
                        print(f"  {tag1} -> {tag2}: {prob:.4f}")