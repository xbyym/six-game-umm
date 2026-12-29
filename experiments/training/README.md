# SwanLab 训练日志与 26 个训练入口

这些文件保留原项目的训练循环及评测调用，适合查阅源码或在已有实验环境中使用。单独克隆本仓库可以运行下方的日志自测。完整训练还依赖原项目的数据加载、模型实现、数据集、预训练权重和本地路径配置。这里仅包含训练入口、两处直接记录评测结果的模块和共享日志工具。

## 先验证日志

在仓库根目录运行以下命令。安装脚本用当前用户的独立虚拟环境安装 SwanLab 0.10.7，需要 Python 3.10+、venv 和支持 `--python` 的 pip。

```bash
bash tools/tracking/swanlab_setup.sh install
python3 tools/tracking/smoke_test.py
```

自测使用离线示例值，验证全局 rank、训练指标、评测指标和退出时的写入。它不会启动模型训练或向云端提交示例。

## 连接云端

在运行训练的账号下登录。默认项目为 `umm`，工作空间默认使用登录账号的个人空间。团队项目可以通过任务环境变量指定。

```bash
bash tools/tracking/swanlab_setup.sh login
export UMM_SWANLAB_PROJECT=umm
# export UMM_SWANLAB_WORKSPACE=your_team
```

集群作业也可以通过密钥管理服务注入 `SWANLAB_API_KEY`。保持密钥仅在任务环境中可见。项目已存在时，请检查它的可见性和成员权限。

## 在自己的训练循环里使用

将 [umm_swan.py](../../tools/tracking/umm_swan.py) 所在目录加入 Python 模块搜索路径，或沿用这里的相对符号链接。从原项目对应的工作目录启动各脚本。部分脚本依赖相对路径、`/mnt/data` 或 `/tmp` 中的缓存。

```python
import umm_swan

umm_swan.start("mask-training", {"batch_per_gpu": batch_size, "steps": steps})
try:
    for step in range(1, steps + 1):
        loss, grad_norm = train_step()
        if step % 10 == 0:
            umm_swan.train(step, loss, optimizer, grad_norm)
        if step % 100 == 0:
            umm_swan.log(step, evaluate(), "Eval")
finally:
    umm_swan.finish()
```

只在配置中传入允许公开的超参数。多卡运行时由全局 rank 0 记录，日志模块不会增加分布式归约。各卡独立的损失显示为 `Train/loss_rank0`，传入已聚合的损失时使用 `reduced=True`。评测指标沿用原始单位与频率。需要上传评测视频时，在 `log` 中明确指定 `video=mp4_path`。

未登录或设置 `SWANLAB_MODE=offline` 时，本地记录在 `~/.local/share/umm-swanlab/logs/`。登录后可用 `bash tools/tracking/swanlab_setup.sh sync /absolute/path/to/run-directory` 补传指定实验。设置 `SWANLAB_MODE=disabled` 可关闭记录。

## 入口索引

| 实验目录 | 训练入口 |
|---|---|
| [Motion20 LoRA](motion20_lora/code/) | train.py |
| [UMM 理解](umm理解/src/) | fit.py |
| [仓库推箱](warehouse_q4/) | direct_train.py、online.py、pilot.py、train40.py、until60.py |
| [Clap](white_motion/clap/) | lance.py、training.py |
| [Cuts](white_motion/cuts/) | run.py、training.py |
| [Diverse](white_motion/diverse/) | fit.py、full.py |
| [Flight80](white_motion/flight80/) | clean.py、dittrain.py、full.py |
| [Follow](white_motion/follow/) | train_video.py、training.py |
| [Logic](white_motion/logic/) | flow.py、lance.py、native.py、temporal.py、training.py |
| [Qwen](white_motion/qwen/) | train.py |
| [Real](white_motion/real/) | lance_proxy.py、training.py |

Cuts 的 `lance.py` 和 Follow 的 `video_metrics.py` 负责记录对应的评测指标。它们不计入 26 个训练入口。
