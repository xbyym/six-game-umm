import zipfile
from pathlib import Path

import pymupdf as pdf

from build import build, sets

boards = [
    "01-shop.png",
    "02-people.png",
    "03-plaza.png",
    "04-gallery.png",
    "05-timing.png",
]
required = boards + ["NotoSC-Regular.otf", "NotoSC-Bold.otf"]
missing = [name for name in required if not Path(name).is_file()]
if missing:
    raise SystemExit(
        "Missing review assets in the current directory: " + ", ".join(missing)
    )
doc = pdf.open()
base = "NotoSC-"
ink = (0.07, 0.14, 0.2)
accent = (0.02, 0.39, 0.37)
muted = (0.28, 0.37, 0.44)
fonts = {
    k: pdf.Font(fontfile=base + v + ".otf")
    for k, v in [("reg", "Regular"), ("heavy", "Bold")]
}


def txt(x, y, t, size=15, c=ink, b=False, limit=None):
    n = "heavy" if b else "reg"
    p.insert_font(fontname=n, fontfile=base + ("Bold" if b else "Regular") + ".otf")
    length = fonts[n].text_length(t, fontsize=size)
    assert x + length < 1180, (x, t, length)
    if limit:
        assert length < limit, (length, t)
    p.insert_text((x, y), t, fontsize=size, fontname=n, color=c)


def line(y):
    p.draw_line((38, y), (1162, y), color=(0.78, 0.83, 0.83), width=0.8)


def wrap(x, y, t, maxw):
    s = ""
    for a in t:
        if fonts["reg"].text_length(s + a, fontsize=15) > maxw:
            txt(x, y, s)
            y += 24
            s = ""
        s += a
    if s:
        txt(x, y, s)


def page(i, title, sub):
    global p
    p = doc.new_page(width=1200, height=796)
    txt(38, 37, "规则世界    /    单次触发与多物体响应", 15, accent, True)
    txt(1090, 37, f"0{i}  /  05", 14, muted)
    line(52)
    txt(38, 101, title, 30, ink, True)
    txt(38, 133, sub, 17, muted)
    line(746)
    txt(
        38,
        774,
        "概念分镜    ·    AI 生成场景，供规则评审使用。实际数据需复用同一首帧，画面中去掉编号。",
        13,
        muted,
    )


for i, (sc, concept, act, a, b, A, B, res, focus, test) in enumerate(sets, 1):
    page(
        i,
        sc + "     /     " + concept,
        "固定动作    "
        + act
        + "。四格展示四种独立结局。第一位表示条件 A，第二位表示条件 B，1 表示满足。",
    )
    p.insert_image(pdf.Rect(38, 165, 809, 679), filename=boards[i - 1])
    txt(38, 711, "复核要点", 15, accent, True)
    wrap(120, 711, focus, 680)
    txt(838, 178, "条件 A", 14, accent, True)
    txt(908, 178, a, 15)
    txt(838, 204, "条件 B", 14, accent, True)
    txt(908, 204, b, 15)
    for j, (ab, t) in enumerate(zip(["00", "01", "10", "11"], res)):
        y = 267 + j * 71
        txt(838, y, ab, 18, accent, True)
        wrap(884, y, t, 276)
    txt(838, 555, "建议的额外测试", 16, accent, True)
    wrap(838, 587, test, 313)
page(
    5,
    "花店     /     两段过程，同一个结局",
    "只按一次铃。左右两端的目标状态相同，区别在第二列。后续响应由上一个状态的完成触发。",
)
p.insert_image(pdf.Rect(38, 160, 997, 640), filename=boards[4])
txt(1011, 249, "上排", 16, accent, True)
txt(1011, 281, "先亮招牌", 17)
txt(1011, 311, "再开帘", 17)
txt(1011, 486, "下排", 16, accent, True)
txt(1011, 518, "先开帘", 17)
txt(1011, 548, "再亮招牌", 17)
txt(38, 682, "评测方法", 16, accent, True)
txt(
    137,
    682,
    "分别记录招牌点亮、窗帘开始移动与完全打开的时间。上排要求先亮灯再移动，下排要求帘子完全打开后才亮灯。",
    15,
)
txt(38, 719, "额外对照", 16, accent, True)
txt(
    137,
    719,
    "另拍一个并行版本。三种视频的末帧完全可以相同，必须比较中间画面才能区分它们。",
    15,
)
build()
doc.save("review.pdf", garbage=4, deflate=True)
q = pdf.open("review.pdf")
assert len(q) == 5
for pg in q:
    print(len(pg.get_text()), len(pg.get_images()))
q[3].get_pixmap(matrix=pdf.Matrix(0.75, 0.75)).save("check.png")
with zipfile.ZipFile("multi-object-review.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in boards + ["review.pdf", "inputs.jsonl", "expected.jsonl"]:
        z.write(f)
