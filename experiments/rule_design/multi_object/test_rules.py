import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from build import build


class RuleTest(unittest.TestCase):
    def test_design(self):
        cwd = Path.cwd()
        with TemporaryDirectory() as folder:
            try:
                os.chdir(folder)
                inputs, answers = build()
                for name, rows in [("inputs", inputs), ("expected", answers)]:
                    written = Path(name + ".jsonl").read_text(encoding="utf-8")
                    self.assertEqual(list(map(json.loads, written.splitlines())), rows)
            finally:
                os.chdir(cwd)
        example = Path(__file__).with_name("example.json")
        self.assertEqual(
            json.loads(example.read_text(encoding="utf-8")),
            {"inputs": inputs[14:16], "expected": answers[14:16]},
        )
        self.assertEqual(len(inputs), 18)
        self.assertEqual(len(answers), 18)
        self.assertEqual(len({r["id"] for r in inputs}), 18)
        for x, y in zip(inputs, answers, strict=True):
            self.assertEqual(x["id"], y["id"])
            self.assertTrue({"stages", "forbidden", "cell", "review"}.isdisjoint(x))
        for start in range(0, 16, 4):
            cases = inputs[start : start + 4]
            group = answers[start : start + 4]
            self.assertEqual(len({r["action"] for r in cases}), 1)
            self.assertTrue(all(r["rules"] == cases[0]["rules"] for r in cases))
            self.assertEqual([r["cell"] for r in group], ["00", "01", "10", "11"])
            self.assertEqual(
                [list(r["conditions"].values()) for r in cases],
                [[0, 0], [0, 1], [1, 0], [1, 1]],
            )
            self.assertEqual(group[0]["stages"], [])
            targets = set(group[0]["forbidden"])
            for row in group:
                changed = {v for stage in row["stages"] for v in stage}
                self.assertEqual(set(row["forbidden"]), targets - changed)
                self.assertTrue(changed <= targets)
            self.assertEqual(
                group[3]["stages"][0], group[2]["stages"][0] + group[1]["stages"][0]
            )
        self.assertEqual(answers[9]["stages"], [["左灯柱亮蓝光", "右灯柱亮蓝光"]])
        for row in answers[12:15]:
            self.assertIn("卷帘升起", row["forbidden"])
        self.assertEqual(
            answers[15]["stages"], [["圆灯亮橙光", "三角灯亮蓝光"], ["卷帘升起"]]
        )
        self.assertEqual(answers[16]["stages"], answers[17]["stages"][::-1])
        self.assertNotEqual(answers[16]["stages"], answers[17]["stages"])
