# Tepid-H1

MoE + Gated Delta Memory 的 LLM 训练框架。

## 项目概述

| 属性 | 值 |
|------|-----|
| 总参数 | 28.1B (Reference) |
| 激活参数 | 7.7B (MoE 稀疏) |
| 层数 | 48 |
| 上下文长度 | 32K |
| 架构 | MoE + GQA + Delta Memory |
| 测试通过 | 1271 |
| 覆盖率 | 93% |
| Python | 3.10+ |

## 快速开始

```bash
# 安装
pip install -e ".[dev]"

# 运行测试
pytest tests/ -q

# 查看模型配置
python -m tepid_h1.cli plan --variant reference

# 训练 smoke test
python -m tepid_h1.cli train-smoke --steps 10
```

## 架构

```
┌─────────────────────────────────────────────────────┐
│                    Tepid-H1                         │
├─────────────────────────────────────────────────────┤
│  Modeling                                           │
│  ├── Gated Delta Memory (序列建模)                  │
│  ├── GQA Attention (24Q/8K)                        │
│  ├── MoE (64 experts, top-4)                       │
│  └── Local/Global Sparse Attention                 │
├─────────────────────────────────────────────────────┤
│  Training                                           │
│  ├── AdamW + Warmup Cosine Scheduler               │
│  ├── Gradient Checkpointing                        │
│  ├── Mixed Precision (BF16/FP16)                   │
│  └── Governed Checkpoint (可恢复)                  │
├─────────────────────────────────────────────────────┤
│  Storage                                            │
│  ├── Local (NVMe SSD)                              │
│  └── Hugging Face Hub (远程备份)                   │
└─────────────────────────────────────────────────────┘
```

## 训练配置

| 配置 | Smoke | Prototype | Reference |
|------|-------|-----------|-----------|
| 总参数 | 123K | 10M | 28.1B |
| 激活参数 | 111K | 9.4M | 7.7B |
| 层数 | 8 | 8 | 48 |
| Hidden size | 32 | 256 | 3072 |
| Vocab | 128 | 4096 | 81920 |

## 存储

```python
from tepid_h1 import HuggingFaceStorageConfig
from tepid_h1.checkpoint_manager import RemoteCheckpointManager

# 配置远程存储
config = HuggingFaceStorageConfig(
    repo_id="your-username/tepid-h1",
    token=***,  # HF_TOKEN
    save_interval=100,
    max_keep=5,
)

# 使用
manager = RemoteCheckpointManager(
    local_dir="./checkpoints",
    hf_config=config,
)
```

## 硬件需求

| 任务 | 最小配置 | 推荐配置 |
|------|----------|----------|
| Smoke 测试 | CPU | CPU |
| Prototype 训练 | 16GB RAM | 32GB RAM |
| Reference 训练 | 8x H100 80GB | 16x H100 80GB |
| 硬盘 | 500GB | 2TB NVMe |

## 目录结构

```
E:\Tepid-H1\
├── src/tepid_h1/
│   ├── config.py           # 模型配置
│   ├── modeling/           # 核心模型实现
│   ├── training.py         # 训练循环
│   ├── storage/            # 存储适配器 (HF Hub)
│   └── checkpoint_manager.py
├── tests/                  # 1271 测试
├── docs/                   # 文档
├── configs/                # 配置文件
└── pyproject.toml
```

## 状态

- [x] M0: 数据治理框架
- [x] M1: Delta Memory + 注意力
- [x] M2: 训练循环 + Checkpoint
- [x] M3: Agent Runtime 协议
- [x] M4: MoE + 检索评估
- [x] M5: 存储集成 (HF Hub)

## 限制

- Reference 模型需要多 GPU 训练 (当前仅 CPU smoke)
- Triton 后端仅 Linux 支持
- Windows CRLF 影响文件 SHA 计算

## 许可证

MIT
