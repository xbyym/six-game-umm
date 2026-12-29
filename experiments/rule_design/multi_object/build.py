"""Export rule prompts and held-out outcomes without any rendering dependencies."""

import itertools
import json
from pathlib import Path

sets = [
    (
        "花店",
        "两个物体各自响应",
        "按一下柜台上的铜铃",
        "橱窗展示已启用",
        "营业提示已启用",
        "窗帘完全拉开",
        "圆形招牌亮红光",
        [
            "帘子闭合，招牌熄灭",
            "只亮招牌，帘子闭合",
            "只拉开帘子，招牌熄灭",
            "拉开帘子，同时亮起招牌",
        ],
        "黄花瓶保持原位。绣球花一直在帘后，只改变可见性。",
        "先展示三种单独或无响应的情况，留出双响应，检查两条规则能否组合。",
    ),
    (
        "三人门厅",
        "一次拍手，两种人物行为",
        "左侧门口的人拍一次手",
        "集合指令已启用",
        "休息指令已启用",
        "红衣人走到左侧门口",
        "蓝衣人坐到身后的椅子上",
        [
            "两人都站在原处",
            "红衣人不动，蓝衣人坐下",
            "红衣人走到门口，蓝衣人站立",
            "红衣人走到门口，蓝衣人坐下",
        ],
        "发令者留在左侧，椅子位置不变。红衣人的位移和蓝衣人的姿态要分别检查。",
        "复拍时对调红蓝衣色与椅子位置，验证模型跟随身份还是记住坐标。",
    ),
    (
        "广场",
        "一条规则控制两个独立物体",
        "按一次红色按钮",
        "水景模式已启用",
        "导览模式已启用",
        "喷泉喷出水柱",
        "两根灯柱同时亮蓝光",
        [
            "喷泉关闭，两灯熄灭",
            "两灯亮蓝光，喷泉关闭",
            "只有喷泉启动",
            "喷泉启动，两灯同时亮蓝光",
        ],
        "两盏灯分开计分。只亮一盏属于漏响应。长椅和水池边沿保持原状。",
        "增加一组覆盖规则。若右灯处于检修状态，导览模式下仅左灯亮，喷泉仍按水景规则运行。",
    ),
    (
        "展柜",
        "两个响应共同触发第三个物体",
        "按一次黄色按钮",
        "圆灯电路接通",
        "三角灯电路接通",
        "圆灯亮橙光",
        "三角灯亮蓝光",
        [
            "两灯熄灭，卷帘关闭",
            "只亮三角灯，卷帘关闭",
            "只亮圆灯，卷帘关闭",
            "两灯都亮后卷帘升起，露出奖杯",
        ],
        "附加规则要求两灯都已亮起，卷帘才可升起。奖杯没有移动，也没有凭空出现。",
        "只把“两灯都亮”换成“任一灯亮”。此时 01 和 10 的卷帘都应打开，00 与 11 保持原结局。",
    ),
]


def build():
    inputs = []
    answers = []
    for i, (sc, concept, act, a, b, A, B, res, focus, test) in enumerate(sets, 1):
        for j, (aa, bb) in enumerate(itertools.product([0, 1], repeat=2)):
            rules = [f"若{a}，则{A}。", f"若{b}，则{B}。"]
            if i == 4:
                rules += ["只有圆灯和三角灯都已亮起，中央卷帘才升起。"]
            x = {
                "scene": sc,
                "action": act,
                "conditions": {a: aa, b: bb},
                "rules": rules,
                "duration_s": 5,
            }
            if i == 3:
                x["rules"][1] = "若导览模式已启用，两根灯柱同时亮蓝光。"
            X = [A]
            Y = ["左灯柱亮蓝光", "右灯柱亮蓝光"] if i == 3 else [B]
            groups = [X * aa + Y * bb] if aa or bb else []
            targets = X + Y
            if i == 4:
                targets += ["卷帘升起"]
                if aa and bb:
                    groups += [["卷帘升起"]]
            inputs.append(x)
            answers.append(
                {
                    "board": i,
                    "cell": str(aa) + str(bb),
                    "stages": groups,
                    "forbidden": [
                        z
                        for z in targets
                        if z not in set(itertools.chain.from_iterable(groups))
                    ],
                    "review": res[j],
                    "checks": focus,
                }
            )
    for key, rule, stages in [
        (
            "上排",
            "铃响后招牌先亮红光，确认亮起后窗帘才能开始拉开。",
            [["圆形招牌亮红光"], ["窗帘完全拉开"]],
        ),
        (
            "下排",
            "铃响后窗帘先拉开，完全打开后招牌才能亮红光。",
            [["窗帘完全拉开"], ["圆形招牌亮红光"]],
        ),
    ]:
        inputs.append(
            {"scene": "花店", "action": sets[0][2], "rules": [rule], "duration_s": 5}
        )
        answers.append({"board": 5, "cell": key, "stages": stages, "forbidden": []})
    for i, (x, y) in enumerate(zip(inputs, answers)):
        x["id"] = y["id"] = f"R{i + 1:02}"
    for k, v in [("inputs", inputs), ("expected", answers)]:
        Path(k + ".jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in v)
        )
    assert len(inputs) == len(answers) == 18
    return inputs, answers


if __name__ == "__main__":
    build()
