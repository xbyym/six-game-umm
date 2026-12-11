# 评测与事件 token 注意力消融

## 判分约定

同一个布局固定首帧、动作和噪声，两条规则都正确才计 1。先看该权重的训练回放，再看常规训练布局，最后看验证或测试。六个游戏分别报分。上下两行对应规则 A/B，每行左侧是实录，右侧是预测。

- 固定回放检查刻意重复抽样的训练样例。原版 18 组，因果版排除未对齐起点后为 17 组。
- 训练集拟合检查给每块真实边界和记录历史。15k 的目标事件在原始训练布局通过 285/288，在扩充布局通过 274/288。
- 4 秒短片从真实事件附近开始，第一块之前的历史为空。两块使用种子 5119、5120，每块 4 次去噪。12 秒长片从开局开始，之后只接自己的生成，种子依次为 5119 至 5124。
- 严格画面分检查实录对应位置的像素和持续状态。目标事件分额外按训练集校准的物体位置与落点复核货运、花园、沼泽、回廊。参照无法区分正反例的样本单列，报告实际可判定分母。
- 主事件、最终任务和省略动作的表现分开记录。例如水流方向正确后仍可能没采到花。只检查扳动把手后的水流也会漏掉等待时错误出水的现象。

## 参考结果

下表为历史 15k 权重在 48 个测试布局的结果。4 秒与 12 秒的目标事件分都检查主要事件，长片还要经历事件前的自主生成。

| 游戏 | 检查对象 | 4 秒严格画面 | 4 秒目标事件 | 12 秒主事件 |
|---|---|---:|---:|---:|
| 渡口 | 船靠哪侧 | 8/8 | 8/8 | 8/8 |
| 货运 | 箱子抵达目标位置，避免重复 | 5/8 | 8/8 | 8/8 |
| 花园 | 水流到达哪条支路 | 5/8 | 8/8 | 8/8 |
| 沼泽 | 漂移落点及后续位置 | 1/8 | 8/8 | 8/8 |
| 回廊 | 铃落点和守卫位置 | 5/8 | 8/8 | 6/8 |
| 遗迹 | 该开的门开，另一扇保持关闭 | 8/8 | 8/8 | 6/8 |
| 合计 | 两条规则同时通过 | 32/48 | 48/48 | 44/48 |

## 复现六游戏评测

先完成 [训练手册](TRAINING.md) 中的输入与缓存准备。以下命令假设使用默认输出路径。两张卡执行原版评测，训练程序已产生 14k 的固定回放和 summary.json 时运行。

```bash
set -e
python umm/six_game_event_review.py 14000 --heldout val
python umm/six_game_event_review.py 14000 --heldout test
python umm/six_game_codec_reference.py
python umm/six_game_review_media.py 14000 --heldout test
```

因果评测读取 14k 原版运行配置、15k 权重、训练 latent 和扩充集参照。15k 训练结束时已自动运行。手动复测可使用同一入口。初始 14k 因果掩码对照用于制作三组比较，和原版 14k 共用权重。

```bash
set -e
python -m torch.distributed.run --standalone --nproc_per_node=6 umm/causal_event_review.py 14000 --heldout test
python -m torch.distributed.run --standalone --nproc_per_node=6 umm/causal_event_review.py 15000 --heldout test --long-examples
ROOT=outputs/umm_causal_from14000/audit-015000/six-game-events
for D in "$ROOT" "$ROOT/full-episode-scores"; do
    python umm/score_bell_and_landing_positions.py "$D" train test
    python umm/score_crate_and_water.py "$D" train test
done
python umm/causal_event_media.py 15000 --split test
```

严格判分读取各 split 的 `scores.json`，沼泽和遗迹用 `persistence.json` 复核两个时点。物体位置结果在 `bell-and-landing-positions.json` 和 `crate-and-water-positions.json`。标注视频写到 `outputs/media/`。设置 `UMM_FONT` 可以指定中文字体文件。

## 两卡测试仅让视频读取事件 token

需准备 15k 的权重目录、14k 的 config.json、训练缓存与外置数据。若只拿到 15k 权重，可在空输出目录用 [参考配置](configs/umm_event_simple_from10000.json) 初始化原版运行配置，把 15k 完整权重目录放在 `outputs/umm_causal_from14000/checkpoints/step-015000/`。按训练手册执行 `prepare_causal.py --cache`，并在首次位置判分前运行 `python umm/six_game_codec_reference.py`。

| 模式 | 生成视频可直接读取的理解侧信息 | 轨迹 |
|---|---|---|
| baseline | 当前画面、规则、动作、事件 | 保留 |
| event_with_path | 仅两个事件 token | 保留 |
| event_only | 仅两个事件 token | 屏蔽 |

三组均保留 VAE 首帧锚点、视频自身注意力和历史视频。B/C 对每层视频查询屏蔽当前及过去所有块的组 0、1、2、4。C 额外屏蔽轨迹组 7、8。理解侧继续计算事件，生成侧不接收真实事件标签。该实验衡量已训练权重对各条直接读取路径的依赖。

```bash
set -e
python umm/check_inputs.py --stage attention
python umm/test_event_token_attention.py --check-mask
for phase in train test; do
    for mode in baseline event_with_path event_only; do
        opts=(--preset quick --mode "$mode" --phase "$phase")
        python -m torch.distributed.run --standalone --nproc_per_node=2 umm/test_event_token_attention.py "${opts[@]}"
        python umm/test_event_token_attention.py --report "${opts[@]}"
    done
done
```

快测每游戏取 002、004，合计 12 组。要测全部 48 组，将 `quick` 换成 `full`。若需要同时生成 12 秒长片，在推理命令末尾添加 `--long`，然后在短片报告之外再运行一次带 `--long` 的报告命令。结果按模式保存在 `outputs/umm_attention_15000_2gpu/`。两个预设都会对 002、004 补做触发与等待对照，在 `action-check/` 中逐例检查。更换权重、噪声或修改掩码后用新的 `--out` 目录，以免复用旧视频。
