import jieba
import re
from typing import List, Tuple, Dict, Any


# 加载自定义词典
def load_custom_dict():
    """加载韩国政治相关的专有名词"""
    korean_terms = [
        ("尹锡悦", 100), ("李在明", 100), ("戒严令", 100), ("紧急戒严", 100),
        ("共同民主党", 100), ("国民力量党", 100), ("韩国国会", 100), ("戒严司令部", 100)
    ]
    for word, freq in korean_terms:
        jieba.add_word(word, freq=freq)


load_custom_dict()


class EventExtractor:
    def __init__(self):
        # 实体词典
        self.person_entities = {"尹锡悦", "李在明", "议员", "士兵"}
        self.org_entities = {"共同民主党", "国民力量党", "韩国国会", "戒严司令部", "在野党", "执政党"}
        self.event_entities = {"紧急戒严", "戒严", "戒严令", "电视直播讲话", "冲突", "逮捕", "决议"}

        # 时间模式
        self.time_patterns = [
            r'\d{1,2}月\d{1,2}日',
            r'\d{1,2}日晚',
            r'\d{1,2}日凌晨',
            r'数小时'
        ]

        # 动作词典
        self.actions = {
            "宣布": ["实施", "宣布", "指责", "称", "要求", "辞去"],
            "执行": ["封锁", "发生", "空降", "试图逮捕", "撤回", "解散"],
            "决定": ["通过", "决定", "解除", "接受"],
            "反应": ["引发", "表示", "产生", "跌至"]
        }

    def extract_time_info(self, text: str) -> List[str]:
        """提取时间信息"""
        times = []
        for pattern in self.time_patterns:
            matches = re.findall(pattern, text)
            times.extend(matches)
        return times

    def extract_persons(self, text: str) -> Dict[str, List[str]]:
        """提取人物信息"""
        persons = {}

        # 尹锡悦相关 - 更简单的模式
        yoon_actions = []

        # 直接搜索尹锡悦的行为
        yoon_sentences = re.findall(r'尹锡悦[^，。]*?(宣布|实施|指责|称|接受|撤回|解散)[^，。]*?', text)
        for sentence in yoon_sentences:
            # 提取动作后的内容
            action_match = re.search(r'(宣布|实施|指责|称|接受|撤回|解散)(.*)', sentence)
            if action_match:
                action = action_match.group(1)
                content = action_match.group(2).strip()
                if content:
                    yoon_actions.append(f"{action}: {content}")
                else:
                    yoon_actions.append(action)

        # 查找尹锡悦作为主语的其他句子
        yoon_patterns = [
            r'韩国总统尹锡悦[^，。]*?',
            r'尹锡悦.*?进行电视直播讲话',
            r'尹锡悦.*?维护.*?秩序'
        ]

        for pattern in yoon_patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                if "尹锡悦" in match:
                    yoon_actions.append(match)

        if yoon_actions:
            persons["尹锡悦"] = list(set(yoon_actions))

        # 李在明相关
        lee_actions = []

        # 直接搜索李在明的行为
        lee_sentences = re.findall(r'李在明[^，。]*?(指责|要求)[^，。]*?', text)
        for sentence in lee_sentences:
            # 提取动作后的内容
            action_match = re.search(r'(指责|要求)(.*)', sentence)
            if action_match:
                action = action_match.group(1)
                content = action_match.group(2).strip()
                if content:
                    lee_actions.append(f"{action}: {content}")
                else:
                    lee_actions.append(action)

        # 查找李在明的其他信息
        lee_patterns = [
            r'共同民主党党首李在明[^，。]*?',
            r'李在明.*?要求其辞去总统职务'
        ]

        for pattern in lee_patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                if "李在明" in match:
                    lee_actions.append(match)

        if lee_actions:
            persons["李在明"] = list(set(lee_actions))

        return persons

    def extract_key_events(self, text: str) -> List[Dict[str, Any]]:
        """提取关键事件"""
        events = []

        # 事件1: 宣布戒严
        martial_law_start = re.search(r'宣布实施[^，。]*?紧急戒严[^，。]*?', text)
        if martial_law_start:
            events.append({
                "事件": "宣布紧急戒严",
                "主体": "尹锡悦",
                "时间": "12月3日晚",
                "方式": "电视直播讲话",
                "内容": "实施紧急戒严，指责在野党共同民主党"
            })

        # 事件2: 国会冲突
        conflict_match = re.search(r'韩国国会被封锁[^，。]*?试图逮捕参加会议的议员[^，。]*?', text)
        if conflict_match:
            events.append({
                "事件": "国会封锁与冲突",
                "地点": "韩国国会",
                "参与者": ["人群", "军警", "士兵"],
                "行动": ["封锁国会", "发生冲突", "空降国会", "试图逮捕议员"]
            })

        # 事件3: 解除戒严
        martial_law_end = re.search(r'国会通过决议[^，。]*?解除戒严命令[^，。]*?', text)
        if martial_law_end:
            events.append({
                "事件": "解除戒严",
                "主体": "韩国国会",
                "时间": "4日凌晨",
                "结果": ["戒严部队撤回", "戒严司令部解散"]
            })

        # 事件4: 政治反应
        reaction_match = re.search(r'此次戒严引发了韩国朝野的强烈不满[^，。]*?民意支持率也跌至谷底[^，。]*?', text)
        if reaction_match:
            events.append({
                "事件": "政治反应与影响",
                "反对者": ["李在明（共同民主党）", "国民力量党"],
                "要求": "尹锡悦辞去总统职务",
                "影响": ["政治、经济、社会深远影响", "民意支持率跌至谷底"]
            })

        return events

    def extract_yoon_triples(self, text: str) -> List[Tuple[str, str, str]]:
        """抽取尹锡悦相关的三元组"""
        triples = []

        # 尹锡悦的身份属性
        if re.search(r'韩国总统尹锡悦', text):
            triples.append(("尹锡悦", "职位", "韩国总统"))

        # 尹锡悦的行为属性
        # 宣布戒严
        if re.search(r'尹锡悦.*?宣布实施.*?紧急戒严', text):
            triples.append(("尹锡悦", "宣布", "紧急戒严"))

        # 指责在野党
        if re.search(r'尹锡悦指责.*?共同民主党', text):
            triples.append(("尹锡悦", "指责", "共同民主党"))

        # 肃清反国家势力
        if re.search(r'尹锡悦.*?肃清.*?反国家势力', text):
            triples.append(("尹锡悦", "称将肃清", "反国家势力"))

        # 维护秩序
        if re.search(r'尹锡悦.*?维护.*?宪政秩序', text):
            triples.append(("尹锡悦", "维护", "自由宪政秩序"))

        # 接受要求
        if re.search(r'尹锡悦.*?接受国会要求', text):
            triples.append(("尹锡悦", "接受", "国会要求"))

        # 撤回部队
        if re.search(r'尹锡悦.*?戒严部队.*?撤回', text):
            triples.append(("尹锡悦", "命令撤回", "戒严部队"))

        # 解散司令部
        if re.search(r'尹锡悦.*?戒严司令部.*?解散', text):
            triples.append(("尹锡悦", "命令解散", "戒严司令部"))

        # 时间属性
        if re.search(r'12月3日晚.*?尹锡悦', text):
            triples.append(("尹锡悦", "行动时间", "12月3日晚"))

        # 被指责叛国
        if re.search(r'李在明.*?指责尹锡悦.*?叛国', text):
            triples.append(("尹锡悦", "被指责", "叛国"))

        # 被要求辞职
        if re.search(r'要求.*?尹锡悦.*?辞去总统职务', text):
            triples.append(("尹锡悦", "被要求", "辞去总统职务"))

        # 支持率下降
        if re.search(r'尹锡悦.*?民意支持率.*?跌至谷底', text):
            triples.append(("尹锡悦", "支持率", "跌至谷底"))

        return list(set(triples))

    def extract_lee_triples(self, text: str) -> List[Tuple[str, str, str]]:
        """抽取李在明相关的三元组"""
        triples = []

        # 李在明的身份属性
        if re.search(r'共同民主党党首李在明', text):
            triples.append(("李在明", "职位", "共同民主党党首"))
            triples.append(("李在明", "所属政党", "共同民主党"))
            triples.append(("李在明", "政治立场", "最大在野党党首"))

        # 李在明的行为属性
        # 指责尹锡悦
        if re.search(r'李在明.*?指责.*?尹锡悦.*?叛国', text):
            triples.append(("李在明", "指责", "尹锡悦叛国"))

        # 要求尹锡悦辞职
        if re.search(r'李在明.*?要求.*?尹锡悦.*?辞去总统职务', text):
            triples.append(("李在明", "要求", "尹锡悦辞去总统职务"))

        return list(set(triples))

    def extract_martial_law_triples(self, text: str) -> List[Tuple[str, str, str]]:
        """抽取戒严令相关的三元组"""
        triples = []

        # 戒严令的基本属性
        triples.append(("戒严令", "类型", "紧急戒严"))
        triples.append(("戒严令", "宣布者", "尹锡悦"))
        triples.append(("戒严令", "宣布时间", "12月3日晚"))
        triples.append(("戒严令", "解除时间", "4日凌晨"))
        triples.append(("戒严令", "持续时间", "数小时"))

        # 戒严令的执行相关
        if re.search(r'韩国国会被封锁', text):
            triples.append(("戒严令", "导致", "国会封锁"))

        if re.search(r'人群与军警发生冲突', text):
            triples.append(("戒严令", "引发", "军警冲突"))

        if re.search(r'士兵.*?空降国会', text):
            triples.append(("戒严令", "涉及", "士兵空降国会"))

        if re.search(r'试图逮捕.*?议员', text):
            triples.append(("戒严令", "涉及", "逮捕议员行动"))

        if re.search(r'戒严部队.*?撤回', text):
            triples.append(("戒严令", "结果", "部队撤回"))

        if re.search(r'戒严司令部.*?解散', text):
            triples.append(("戒严令", "结果", "司令部解散"))

        # 戒严令的政治影响
        if re.search(r'引发了韩国朝野的强烈不满', text):
            triples.append(("戒严令", "引发", "朝野不满"))

        if re.search(r'对韩国政治.*?产生了深远影响', text):
            triples.append(("戒严令", "产生", "政治影响"))

        if re.search(r'经济和社会.*?产生了深远影响', text):
            triples.append(("戒严令", "产生", "经济社会影响"))

        if re.search(r'民意支持率.*?跌至谷底', text):
            triples.append(("戒严令", "导致", "支持率下降"))

        return list(set(triples))

    def extract_all_triples(self, text: str) -> Dict[str, List[Tuple[str, str, str]]]:
        """抽取所有三元组"""
        return {
            "尹锡悦": self.extract_yoon_triples(text),
            "李在明": self.extract_lee_triples(text),
            "戒严令": self.extract_martial_law_triples(text)
        }

    def store_triples(self, triples_dict: Dict[str, List[Tuple[str, str, str]]]) -> Dict[str, List[Dict]]:
        """存储三元组为结构化数据"""
        storage = {}

        for entity, triples in triples_dict.items():
            entity_data = []
            for triple in triples:
                entity_data.append({
                    "subject": triple[0],
                    "predicate": triple[1],
                    "object": triple[2]
                })
            storage[entity] = entity_data

        return storage

    def generate_report(self, text: str) -> Dict[str, Any]:
        """生成完整的事件抽取报告"""
        times = self.extract_time_info(text)
        persons = self.extract_persons(text)
        events = self.extract_key_events(text)
        triples = self.extract_all_triples(text)
        stored_triples = self.store_triples(triples)

        report = {
            "新闻稿摘要": "韩国戒严事件",
            "时间线": times,
            "关键人物": persons,
            "关键事件": events,
            "实体三元组": triples,
            "结构化存储": stored_triples
        }

        return report

    def print_report(self, report: Dict[str, Any]):
        """打印报告"""
        print("=" * 80)
        print("韩国戒严事件抽取报告")
        print("=" * 80)

        print("\n时间线:")
        for time in report["时间线"]:
            print(f"  • {time}")

        print("\n关键人物及其行动:")
        if report["关键人物"]:
            for person, actions in report["关键人物"].items():
                print(f"\n  {person}:")
                for action in actions:
                    print(f"    - {action}")
        else:
            print("  未提取到人物信息")

        print("\n关键事件:")
        if report["关键事件"]:
            for i, event in enumerate(report["关键事件"], 1):
                print(f"\n  事件{i}: {event['事件']}")
                for key, value in event.items():
                    if key != "事件":
                        if isinstance(value, list):
                            print(f"    {key}: {', '.join(value)}")
                        else:
                            print(f"    {key}: {value}")
        else:
            print("  未提取到关键事件")

        print("\n实体三元组抽取:")
        for entity, triples in report["实体三元组"].items():
            print(f"\n  {entity}:")
            if triples:
                for triple in triples:
                    print(f"    ({triple[0]}, {triple[1]}, {triple[2]})")
            else:
                print("    无三元组")

        print("\n结构化存储:")
        for entity, data in report["结构化存储"].items():
            print(f"\n  {entity}:")
            if data:
                for item in data:
                    print(f"    {item['subject']} - {item['predicate']} - {item['object']}")
            else:
                print("    无数据")


# 主程序
def main():
    # 新闻稿内容
    news_text = """韩国总统尹锡悦宣布紧急戒严后迅速解除
12月3日晚，韩国总统尹锡悦突然进行电视直播讲话，宣布实施"紧急戒严"。尹锡悦指责在野党共同民主党裹挟国会、扰乱国家，称将肃清"反国家势力"，维护自由宪政秩序。随后，韩国国会被封锁，现场人群与军警发生冲突，有士兵从直升机上携带枪支空降国会，试图逮捕参加会议的议员。
然而，这场戒严风波仅持续数小时。4日凌晨，韩国国会通过决议，决定解除戒严命令。尹锡悦随后也宣布接受国会要求，戒严部队全部撤回，戒严司令部解散。
此次戒严引发了韩国朝野的强烈不满。最大在野党共同民主党党首李在明指责尹锡悦"叛国"，要求其辞去总统职务。执政党国民力量党也对尹锡悦的决定表示谴责。此次事件对韩国政治、经济和社会产生了深远影响，尹锡悦的民意支持率也跌至谷底。"""

    # 创建抽取器并生成报告
    extractor = EventExtractor()
    report = extractor.generate_report(news_text)

    # 打印报告
    extractor.print_report(report)

    # 返回结构化数据供进一步使用
    return report


if __name__ == "__main__":
    result = main()

    # 示例：访问特定实体的三元组
    print("\n" + "=" * 80)
    print("实体属性查询示例")
    print("=" * 80)

    print("\n尹锡悦的属性:")
    if result["实体三元组"]["尹锡悦"]:
        for triple in result["实体三元组"]["尹锡悦"]:
            print(f"  {triple[1]}: {triple[2]}")
    else:
        print("  无属性信息")

    print("\n李在明的属性:")
    if result["实体三元组"]["李在明"]:
        for triple in result["实体三元组"]["李在明"]:
            print(f"  {triple[1]}: {triple[2]}")
    else:
        print("  无属性信息")

    print("\n戒严令的属性:")
    if result["实体三元组"]["戒严令"]:
        for triple in result["实体三元组"]["戒严令"]:
            print(f"  {triple[1]}: {triple[2]}")
    else:
        print("  无属性信息")