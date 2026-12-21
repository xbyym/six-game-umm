# 三维 UMM 训练与实测结果

本页对应 2026-12-21 完成的 P0 实验。旧版六游戏从 10k 续训的说明仍在 [TRAINING.md](TRAINING.md)。本次选了其中两个游戏，分别使用普通三维与写实三维渲染。写实域也是引擎合成画面。

## 先看结果

**冻结理解模型后，保留它每层的事件特征，在两个域的未见规则上都优于只传预测事件类别。** 以写实域为例，原生 E 在 1,000 对中通过 563 对，预测事件 P 通过 407 对，相差 15.6 个百分点。两者在完整验证集只差 1 对。验证表现接近，仍可能在未见规则上拉开差距。

| 渲染域 | 生成条件 | 生成更新 | 末段 loss | 验证 /144 对 | 测试 A /1000 对 | 测试 B /1000 对 | 测试 C /1000 对 |
|---|---|---:|---:|---:|---:|---:|---:|
| 普通三维 | 原生 E | 5,000 | 0.003183 | 112 | 853 | 733 | 552 |
| 普通三维 | 预测事件 P | 5,000 | 0.005157 | 115 | 761 | 782 | 448 |
| 写实三维 | 原生 E | 5,000 | 0.003020 | 111 | 844 | 749 | 563 |
| 写实三维 | 预测事件 P | 5,000 | 0.003538 | 112 | 692 | 717 | 407 |

- A 的规则在理解和生成训练中都出现过。B 的规则只在理解训练中出现过。C 的规则在两侧都留出。三个测试集各自使用独立布局，每个集合各含仓库 500 对、河岸 500 对。每关 96 条规则按 56 / 20 / 20 划分。
- 每对固定首帧、四次操作、起始轨迹控制和噪声，只换规则。评分只看两份真值有差异的时空位置。对其中一个输出，令 `a` 为它与本条真值的平均绝对误差，`b` 为与另一条真值的误差，`d` 为两份真值的平均绝对差。两边都满足 `(b-a)/d ≥ 0.25` 和 `a/d ≤ 0.45` 才算通过。[原始评分函数](transfer_v2/generation/measure.py)还检查了差异位置数量。
- 该指标衡量规则变化对应的画面差异。它不保证整段视频的人物运动、手中物品或每一帧都正确。每组只训一个种子，父生成器已有连续特征训练经历。E 和 P 都使用 UMM，这组对照不能证明 UMM 优于纯生成。
- E 复用各域已有的 5k 模型并重新推理。P 在每个域从与 E 相同的父模型另训 5k。表中 loss 是第 4,510 至 5,000 步每 10 步记录一次的 50 个采样值的均值。展示固定终点，未用 C 选权重。

[每 500 步的验证曲线数据](results/p0/learning.csv) · [训练日志](results/p0/logs/) · [模型及父权重 SHA256](results/p0/checkpoints.json) · [逐对评分](results/p0/pair-margins.csv) · [计数表](results/p0/p0-summary.csv)

在仓库根目录运行 `python3 results/p0/verify.py` 即可离线校验源码清单、训练日志、采样顺序摘要、loss 和 12,000 条配对评分。只用 Python 3.10+ 标准库。脚本从记录的两侧 margin 和最大误差重算通过数，不会重新生成视频或解码原片。Windows 检出时建议使用 `git -c core.autocrlf=false clone` 保持源码字节一致。

## 一条训练样本怎样经过模型

每个域使用 A 组 20,000 段视频，仓库和河岸各 10,000 段。每段 640 × 640、4 fps、4 秒，含起始帧共 17 帧。动作来自上下左右、交互、使用道具。每条视频拆为两个连续的两动作块，每块内部双向生成。

```text
第 1 块    帧 0  + 规则 + 动作 1、2   →  两个事件位置   →  生成帧 1–8
第 2 块    帧 8  + 规则 + 动作 3、4   →  两个事件位置   →  生成帧 9–16
```

训练时两块都读真实起始画面。闭环测试时第二块取模型生成的第 8 帧，重新定位并判断事件。两组共享起始图像、按键和从可见画面及按键推导的轨迹。每块 310 个生成位置，包含首帧 100 个、每次动作 5 个轨迹位置和 100 个未来视频位置。轨迹还经 MLP 加到视频特征上。真实未来轨迹只参与目标和损失构造。见 [轨迹计算](transfer_v2/stages3d.py)、[条件读取](transfer_v2/generation/conditioning.py) 和 [生成器](transfer_v2/generation/generative.py)。

| 组别 | 冻结理解侧提供什么 | 生成侧如何读取 |
|---|---|---|
| E / `implicit` / `3e` | 36 层上两个动作对应的事件 K/V，不额外取视觉 K/V | 各层把事件 K/V 加入注意力的键和值。连续特征不经过文字解码 |
| P / `pred` | 每个动作预测一个 top-1 事件类别，包含无事件 | 可训练的[事件表](transfer_v2/p0/labeling.py)把类别变成逐层 K/V，与 E 同样占两个位置。并发事件对应的向量相加后除以事件数平方根 |

两组均冻结该域已适配 500 步的状态监督版理解模型 `us` 和 Wan VAE。生成训练更新生成器全部参数，P 还更新事件表。P 的训练标签由冻结模型按块预测，生成器不直接读取规则文本、类别置信度或未来状态。详见 [离散条件实现](transfer_v2/p0/discrete.py) 和 [运行入口](transfer_v2/p0/runner.py)。

## 初始化、批量与损失

| 域 | E 和 P 共同起点 | 训练数据 |
|---|---|---|
| `three` | 二维 S1 的 `step-010000.pt` | 普通三维渲染 |
| `real` | 普通三维原生 E 的 `step-005000.pt` | 写实三维渲染 |

每次分叉新建 AdamW。6 张 H100 80 GB，每卡 32 块，累积 1 次，全局每次更新 192 块即 96 段视频。5,000 步共 480,000 段曝光，相当于 24 遍训练集。训练种子 15011。BF16 模型、FP32 主权重，AdamW 的 β 为 (0.9, 0.95)，权重衰减 0.01，梯度范数上限 1。主干和 head 的标称峰值学习率分别为 3.6e-5 和 1.05e-4，乘 100 步预热系数和从第 1 步开始的余弦衰减系数，末步为标称值的 10%。[优化器](transfer_v2/generation/genopt.py) · [训练循环](transfer_v2/generation/fit.py)

目标是相对静止首帧的干净潜变量残差。采样噪声和时间后，模型预测干净端点。日志里的 `loss = video + 0.35 × local`。其中 `video` 包含变化幅度加权 MSE 和 0.5 倍的规则差异区域 MSE，`local` 是沿人物轨迹的局部潜变量 MSE。区域图只用来算误差，不喂给生成器。生成阶段没有单独的问答、状态、事件或坐标损失。

## 如何在已有实验资产上训练

这是训练源码和记录。仓库没有附带父权重、原始视频、理解权重、VAE、优化器或多 TB 缓存。以下命令以已有实验资产为前提。首次迁移请先核对文件，使用独立工作目录，避免覆盖原始实验。仅复核上表无需这些资产。

1. Linux、Bash、`flock`、6 张可见 GPU。记录环境为 Python 3.10.12、PyTorch 2.6.0+cu124、FlashAttention 2.7.4.post1、Triton 3.2.0、Transformers 4.49.0、NumPy 1.26.4、OpenCV headless 4.11.0.86、safetensors 0.5.3。让 `python3` 和训练解释器都能访问相应依赖。三维重渲染另需 MuJoCo、OSMesa 和[写实素材](transfer_v2/real/METHODS.md)。
2. 仓库根目录的 `models/lance/` 需要 `Qwen2.5-VL-ViT/` 配置及 `Lance_3B_Video/tokenizer.json`。在持久目录放置父权重、元数据、`<域>/data/`、`<域>/us/` 及对应的 3e 记录。在本地工作目录恢复 `<域>/{frames,work,references,us,gen}` 和 `<域>/lance.safetensors`。其中 `work` 包含 manifest、动作块、模板等，`gen` 包含 Wan2.2 VAE、潜变量、索引和训练区域图。E 训练还需要冻结特征缓存。准备脚本会核对训练顺序、首帧、事件和文件摘要。
3. 原训练目录中部分配置记录了绝对路径和文件修改时间。迁移时须核对 `config.json` 的 `init`、`report/all-weights` 下的权重登记和实际文件。保留原始摘要并先核对内容，避免混用不同运行的缓存。为新实验使用独立的 `p0` 输出目录，已有 `finished.json` 时启动器会跳过训练。

```bash
# 从仓库根目录开始。替换为已恢复相应实验资产的绝对路径
export UMM_STORE=/path/to/persistent/transfer_v2
export UMM_SCRATCH=/path/to/local/transfer_v2
export UMM_PYTHON="$(command -v python3)"
cd transfer_v2
```

### 1. 准备原生 E

普通三维先于写实域完成。若已有 E 及对应配置和登记文件，可直接进入第 2 步。以下为数据与选型文件已准备好的环境下的分阶段入口。已有同版缓存时按需跳过已完成的阶段。

```bash
# 普通三维在独立子 shell 中 source three/env.sh。此处以写实域为例
(
  set -eo pipefail
  source real/env.sh
  VAE_MICRO=18 bash three/run.sh z
  bash three/run.sh under
  bash three/run.sh cache
  GEN_MICRO=32 GEN_UPDATES=5000 bash three/extra.sh 3e
)
```

`under` 要求已有该域的 `selection.json`、理解训练材料和 `under.ready`，此实验选择 `us`。训练生成器时它已经冻结。数据准备入口为 [普通三维](transfer_v2/three/build.py)、[写实渲染](transfer_v2/real/make_photo.py)、[切块及缓存](transfer_v2/real/prepare_clips.sh)。P0 要用原生 E 的配置校验可比性，只有单个权重文件还不够。

### 2. 分域训练预测事件 P，复测 E

```bash
# 在 transfer_v2/ 下。按需更换为 d=three
(
  set -eo pipefail
  d=real
  (
    source p0/env.sh "$d"
    python3 -u p0/prepare.py
    python3 -u p0/stage.py initial
    python3 -u p0/train_trace.py
    python3 -u p0/stage.py implicit
  )
  bash p0/run.sh "$d" predict
  (source p0/env.sh "$d" && python3 -u p0/teacher_check.py)
  bash p0/run.sh "$d" train pred
  bash p0/run.sh "$d" eval implicit
)
```

`predict` 产生 40,000 个训练块、每块两个预测类别。检查完成后再进行生成训练。`train pred` 在第 0 步和每 500 步验证固定的 48 对，末步另跑 144 对完整验证、A/B/C 及钥匙专项。`eval implicit` 使用原生 E 的既有 5k 权重重新推理。训练和推理用同一把六卡锁，按顺序启动。

### 3. 查进度与恢复

- 原生 E 在 `$UMM_STORE/<域>/extra/3e/`，P 在 `$UMM_STORE/p0/<域>/runs/p0-pred/`，E 的复测结果在同级 `p0-implicit/`。
- 查看 `train.jsonl`、`config.json`、`metrics/`、`records/` 和 `finished.json`。单个 `step-005000.pt` 可用于加载生成器，不能代替优化器状态。
- P 的恢复目录为 `$UMM_SCRATCH/p0/<域>/training/p0-pred/`。保留 `resume.json` 与对应 `step % 1000` 子目录的六份分片。核实旧进程已退出、目录完整且配置匹配后，重跑同一条 `train pred` 命令。恢复过程读取优化器和 FP32 主权重，并按恢复步号取样。
- 公开版改用环境变量设置存储路径，默认关闭依赖本地字体的预览。保留训练代码中的真值事件对照，仅作训练与验证，不发布其测试或交叉测试。这里记录的数值来自已完成的服务器实验，未用整理后的公开版重新训练。
