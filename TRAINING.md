# 六游戏 UMM 训练手册

在仓库根目录执行以下命令。参考实验使用单机 6 张 H100 80 GB。先根据已有权重选择起点。

- 已有 10k 和标注包，按第 1 至 4 节续训到 14k，再按第 5 节切换到因果模型。
- 已有完整 14k，先准备第 1、2 节所列数据，直接从第 5 节开始。
- 已有 15k，只做测试，阅读 [评测说明](EVALUATION.md)。

## 1. 环境

参考环境为 Linux、Python 3.10.12、Torch 2.6.0+cu124、FlashAttention 2.7.4.post1。安装支持 libx264 的 FFmpeg。导出带中文标签的视频还需要中文字体。编译 FlashAttention 需要与 PyTorch 匹配的 CUDA 开发环境，也可使用相同版本的预编译 wheel。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install packaging ninja wheel
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
ffmpeg -version
python umm/test_event_token_attention.py --check-mask
```

训练在同一节点启动 6 个进程，每个进程负责一张卡。按调度器已分配的设备运行。原实验的单机设置如下。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export NCCL_IB_DISABLE=1
```

## 2. 外置文件与路径

默认布局如下。也可以用 [runtime_paths.py](umm/runtime_paths.py) 中的环境变量直接指向已有目录。环境变量使用绝对路径，便于各个进程读取同一份数据。

```text
models/lance/                                  UMM_MODELS
  Lance_3B_Video/{model.safetensors,llm_config.json,tokenizer.json}
  Qwen2.5-VL-ViT/config.json
  Wan2.2_VAE.pth
runtime/                                       UMM_RUNTIME
  assets/{art,takes}/
  dataset-v2/{episodes.jsonl,layout-plan.json,groups/...}
  standalone/                                 UMM_STANDALONE
    六游戏无状态码_训练验证测试.zip
    joint-paired/checkpoints/step-010000/
      ready.json
      io-vision-readouts.pt
      layer-00.pt ... layer-35.pt
datasets/六游戏事件扩充/                          UMM_EXTRA
  train.jsonl
  各布局目录及其 npz 录像
  remaining-four/{train.jsonl,layouts.json,ready.json,各布局目录...}
outputs/                                       UMM_OUTPUTS
  latent-cache/                                UMM_CACHE
  umm_event_simple_from10000/
  umm_causal_from14000/
  weights/{native,causal}/
  media/
```

`UMM_STANDALONE` 下只放一个标注 ZIP，根目录含 `train.jsonl`、`val.jsonl`、`test.jsonl`。录像按 `episodes.jsonl` 内的相对路径定位。训练使用 256×256 RGB，VAE 编码前放大到 320×320。模型和素材可以用软链接接入。输出和缓存需要可写，运行另一组实验时应使用独立输出目录。缓存键来自样例 ID，更改数据内容或 VAE 后要换缓存目录。

如果已有完整扩充集，跳过下面三条命令。只有原始 `dataset-v2`、素材和标注包时，在新的扩充目录中依次运行。先生成回廊与遗迹，再生成其余四个游戏，最后校验布局隔离、帧、标签和摘要。

```bash
python umm/expand_event_layouts.py
python umm/extend_remaining_games.py
python umm/validate_remaining_games.py
```

## 3. 数据流、动作和损失

每条样例读取首帧、规则文本及两步动作。每步动作由移动方向和操作键组成。理解侧编码当前图片，按规则、动作一、事件一、动作二、事件二的顺序处理条件。事件 token 由模型计算，真实事件标签只用于监督。理解侧同时预测人物脚点，生成侧从脚点和移动指令构造两段显式轨迹。横向与纵向的名义位移分别为 32、22 个原图像素，每步插值成 5 个点。碰撞和特殊地形仍需模型学习。

冻结 Wan VAE，编码静止首帧序列和真实片段。对目标 latent 和带 0.3 倍噪声的静止 latent 插值，用速度预测学习变化。14k 和 15k 沿用同一个目标。

```text
w = 1 + 5 × clamp(mean_channel(abs(z_target - z_static)) / 0.25, 0, 1)
flow = sum(w × mean_channel((v_pred - v_target)²)) / sum(w)
loss = flow + 0.15 × semantic
```

人物、道具、门和其他像素变化共用同一权重图。semantic 内部监督事件、交互标记、物体定位、可见性与纹章颜色等。10k 后去掉独立 alignment、pair 和 pixel 损失。具体实现见 [flow 加权](umm/simple_event_train.py) 和 [semantic 定义](umm/train_understanding.py)。

采样时约 20% 从固定回放池抽取，余下部分先均匀选择游戏，再以 70% 概率选有事件的样例。因果版还受到每卡历史长度预算约束。训练时需要同时检查触发与等待样例，防止模型只靠画面猜下一步。

## 4. 从 10k 续训到 14k

```bash
set -e
python umm/check_inputs.py --stage native
python -m torch.distributed.run --standalone --nproc_per_node=6 umm/simple_event_train.py --steps 10500 --batch 16 --interval 500
python -m torch.distributed.run --standalone --nproc_per_node=6 umm/simple_event_train.py --steps 12000 --batch 64 --interval 500
python -m torch.distributed.run --standalone --nproc_per_node=6 umm/simple_event_train.py --steps 14000 --batch 64 --interval 500 --remaining-four
```

`--steps` 是目标总步数。第一次从 joint-paired 10k 恢复模型权重，并新建 Adafactor。生成侧学习率 3e-4，理解侧 1e-6，梯度范数裁剪到 1。之后每次启动自动读取本次运行目录里最近的完整 checkpoint，恢复模型和优化器。中断时从相应阶段的命令继续，保留运行目录里的 config.json。

| 步数 | 每卡样例 | 全局样例 | 数据变化 |
|---|---:|---:|---|
| 10,001–10,500 | 16 | 96 | 原始录像 10,944 个窗口，加回廊和遗迹 3,168 个窗口 |
| 10,501–12,000 | 64 | 384 | 11,001 步起加入投铃之后守卫响应的固定回放 |
| 12,001–14,000 | 64 | 384 | 加入其余四游戏 8,448 个窗口，合计 22,560 |

原实验在 6 张 H100 上续训 4,000 步，按各段日志估算训练约 20 小时 51 分钟，包含停顿和评测总跨度约 29 小时 36 分钟。显存较小时先加 `--calibrate` 试跑 3 步，查看显存峰值再选 batch。该选项只在进程内更新，不发布训练权重。

## 5. 从 14k 训练因果版

需要 `outputs/umm_event_simple_from10000/config.json` 与 `checkpoints/step-014000/` 下的完整 36 层、视觉与读出参数、`optimizer.pt` 和 `ready.json`。迁移历史实验时，配置可使用 [14k 参考配置](configs/umm_event_simple_from10000.json)，其中的回放 ID 必须匹配数据。已有上节输出时直接使用生成的配置。

因果训练从开局保留所有已完成的块，读取真实训练历史。推理使用模型自己的上一块生成结果。一个块对应两个 action、8 个新视频帧。每个 GPU 最多打包 72 个块，历史与当前块都占预算，实际参与监督的样例数随历史长度变化。

```bash
set -e
python -m torch.distributed.run --standalone --nproc_per_node=6 umm/prepare_causal.py --cache
python umm/prepare_causal.py --references
python umm/check_inputs.py --stage causal
python -m torch.distributed.run --standalone --nproc_per_node=6 umm/causal_event_train.py --blocks 72 --updates 1000 --interval 250
```

缓存步骤跳过已编码的训练样例。参照生成在 CPU 上回放扩充训练集，核对每对规则的帧与动作，生成最终 576 布局评测所需的额外元数据。`--updates` 从固定起点 14,000 计算，所以续跑到 15k 仍使用 1,000。需要先测峰值时追加 `--calibrate --depth 6`。

## 6. 保存与评测

`train.jsonl` 记录损失、梯度及显存。权重写入 `outputs/weights/`，通过 `checkpoints/step-XXXXXX` 相对软链接发布。移动权重时一起保留目标目录或复制实际文件。启动时只识别带 `ready.json` 的目录。

原版每 500 步保存并评测。因果版额外检查 14,050 步，之后按间隔评测。历史代码在 14,250 和最终步使用 test，其余里程碑使用 val，因此这次实验的 test 曾在中途被查看。固定回放、常规训练、验证和测试分别报告。详见 [评测说明](EVALUATION.md)。
