# Tepid-H1 API Reference

## 配置模块 (`tepid_h1.config`)

### `TepidH1Config`

模型配置数据类，定义所有超参数。

```python
from tepid_h1.config import TepidH1Config

# 原型配置（小规模，用于测试）
config = TepidH1Config.prototype()

# 参考配置（28B 规模）
config = TepidH1Config.reference_28b_a7b()

# 烟雾测试配置（最小规模）
config = TepidH1Config.smoke()
```

#### 属性

| 属性 | 类型 | 说明 |
|------|------|------|
| `vocab_size` | int | 词汇表大小 |
| `hidden_size` | int | 隐藏层维度 |
| `num_layers` | int | 网络层数（必须是 8 的倍数）|
| `num_query_heads` | int | Query 头数 |
| `num_kv_heads` | int | KV 头数 |
| `head_dim` | int | 每头维度（必须为偶数）|
| `local_window` | int | 局部注意力窗口大小 |
| `dense_intermediate_size` | int | Dense SwiGLU 中间维度 |
| `moe_num_experts` | int | MoE 专家数量 |
| `moe_top_k` | int | 路由选择的专家数 |
| `moe_expert_intermediate_size` | int | 专家中间维度 |
| `moe_shared_intermediate_size` | int | 共享专家中间维度 |
| `max_position_embeddings` | int | 最大位置嵌入数 |
| `rms_norm_eps` | float | RMSNorm epsilon |
| `dropout` | float | Dropout 概率 |
| `tie_word_embeddings` | bool | 是否绑定词嵌入 |
| `rotary_theta` | float | RoPE 旋转角度参数 |

#### 方法

- `layer_plan` - 返回层计划 tuple
- `module_counts()` - 返回模块统计 dict
- `to_dict()` - 序列化为 dict
- `prototype()` - 创建原型配置
- `smoke()` - 创建烟雾测试配置
- `reference_28b_a7b()` - 创建 28B 参考配置

### `SequenceMixer` 枚举

- `DELTA` - Gated Delta Memory
- `LOCAL_ATTENTION` - 局部精确注意力
- `GLOBAL_SPARSE_ATTENTION` - 全局稀疏注意力

### `ChannelMixer` 枚举

- `DENSE` - Dense SwiGLU
- `MOE` - Top-K Routed MoE

---

## 模型模块 (`tepid_h1.modeling`)

### `TepidH1CausalLM`

因果语言模型，包含 TepidH1 主干和 LM Head。

```python
from tepid_h1.config import TepidH1Config
from tepid_h1.modeling import TepidH1CausalLM

config = TepidH1Config.smoke()
model = TepidH1CausalLM(config)

# 前向传播
output = model(input_ids, labels=labels)
```

### `TepidH1Model`

模型主干，包含 token 嵌入和多层块。

### `TepidH1Output`

模型输出数据类。

| 字段 | 类型 | 说明 |
|------|------|------|
| `last_hidden_state` | Tensor | 最后一个隐藏状态 |
| `delta_states` | tuple[Tensor, ...] | Delta 层状态 |
| `attention_states` | tuple[AttentionState, ...] | 注意力层状态 |
| `logits` | Tensor | 词汇表 logits |
| `loss` | Tensor | 训练损失 |

### 层模块 (`tepid_h1.modeling.layers`)

- `RMSNorm` - RMS 归一化
- `SwiGLU` - SwiGLU 激活函数层
- `GatedDeltaMemoryReference` - Delta Memory 参考实现（逐 token）
- `GatedDeltaMemoryEager` - Delta Memory 优化实现（批处理）
- `GQAAttentionReference` - GQA 注意力参考实现
- `GQAAttentionNative` - GQA 注意力原生实现（使用 SDPA）
- `GlobalSparseAttentionReference` - 全局稀疏注意力参考
- `RoutedMoEReference` - Top-K 路由 MoE 参考实现

---

## 训练模块 (`tepid_h1.training`)

### `WarmupCosineScheduler`

学习率调度器，支持 warmup + cosine decay。

```python
from tepid_h1.training import WarmupCosineScheduler

scheduler = WarmupCosineScheduler(
    optimizer,
    warmup_steps=100,
    total_steps=1000,
    min_lr_ratio=0.1,
)
scheduler.step()  # 推进一步
```

### `causal_lm_train_step()`

执行单个训练步骤。

```python
from tepid_h1.training import causal_lm_train_step

metrics = causal_lm_train_step(
    model,
    input_ids,
    optimizer,
    labels=labels,
    max_gradient_norm=1.0,
)
```

返回 `TrainStepMetrics`：loss, gradient_norm, trained_tokens, learning_rate

### `evaluate_causal_lm()`

执行评估。

```python
from tepid_h1.training import evaluate_causal_lm

metrics = evaluate_causal_lm(model, batches)
```

返回 `EvaluationMetrics`：loss, perplexity, evaluated_tokens, batches

### `save_checkpoint()` / `load_checkpoint()`

检查点持久化和恢复。

```python
from tepid_h1.training import save_checkpoint, load_checkpoint

save_checkpoint("ckpt.pt", model=model, optimizer=optimizer, scheduler=scheduler, step=100)
state = load_checkpoint("ckpt.pt", model=model, optimizer=optimizer, scheduler=scheduler)
```

---

## Agent 模块 (`tepid_h1.agent`)

### `AgentRuntime`

Agent 执行循环。

```python
from tepid_h1.agent import AgentRuntime, RuntimeDependencies

runtime = AgentRuntime(deps, max_retries=3)
answer = runtime.run(task="What is 2+2?", max_steps=10)
```

### 协议 (`tepid_h1.agent.protocols`)

- `AgentModel` - 生成动作的模型协议
- `ContextBuilder` - 构建上下文的协议
- `PolicyEngine` - 授权策略的协议
- `ToolGateway` - 执行工具的协议
- `Verifier` - 验证答案的协议
- `Telemetry` - 遥测记录协议

### 默认实现 (`tepid_h1.agent.defaults`)

- `StateContextBuilder` - 返回完整运行时状态
- `AllowlistPolicy` - 白名单策略
- `ToolRegistry` - 工具注册表
- `EvidenceVerifier` - 证据验证器
- `ListTelemetry` - 事件日志

---

## 数据治理模块 (`tepid_h1.data`)

### 审计 (`tepid_h1.data.audit`)

```python
from tepid_h1.data import load_inventory, audit_inventory

inventory = load_inventory("data_inventory.json")
report = audit_inventory(inventory)
```

### 去污染 (`tepid_h1.data.decontamination`)

```python
from tepid_h1.data import compare_corpora

result = compare_corpora(training_records, benchmark_records, ngram_size=5)
```

### Tokenizer 基准 (`tepid_h1.data.tokenizer_benchmark`)

```python
from tepid_h1.data import benchmark_candidate, select_candidate

candidates = [benchmark_candidate(name="64k", vocab_size=64000, ...)]
selection = select_candidate(candidates)
```

---

## 评估模块 (`tepid_h1.evaluation`)

### 检索评估 (`tepid_h1.evaluation.retrieval`)

```python
from tepid_h1.evaluation import generate_retrieval_suite, score_retrieval

cases = generate_retrieval_suite(lengths=(8192, 32768), positions=(0.1, 0.5, 0.9))
score = score_retrieval(answers, predictions)
```

---

## CLI 命令

```bash
# 打印层计划
python -m tepid_h1.cli plan --variant prototype

# 数据审计
python -m tepid_h1.cli data-audit configs/data_inventory.example.json

# 训练烟雾测试
python -m tepid_h1.cli train-smoke --steps 10 --batch-size 2

# Delta 后端验证
python -m tepid_h1.cli delta-validate --backend eager

# MoE 路由平衡报告
python -m tepid_h1.cli moe-balance-report --steps 5

# 检索生成
python -m tepid_h1.cli retrieval-generate --prompts prompts.jsonl --answers answers.jsonl
```

---

## Triton/CUDA 后端 (`tepid_h1.modeling.triton_*`)

Tepid-H1 提供了 Triton/CUDA 加速后端，用于替换 Python 参考实现，提升 GPU 训练和推理性能。

### 后端配置

```python
from tepid_h1.modeling import BackendConfig, BackendType

# 自动选择（有 CUDA 时用 Triton，否则用 Reference）
config = BackendConfig()

# 强制使用 Triton
config = BackendConfig(backend=BackendType.TRITON, force_cuda=True)

# 强制使用 Reference
config = BackendConfig(backend=BackendType.REFERENCE)
```

### 后端选择

```python
from tepid_h1.modeling import (
    create_sequence_mixer,
    create_channel_mixer,
    get_backend_info,
    SequenceMixer,
    ChannelMixer,
)
from tepid_h1.config import TepidH1Config

config = TepidH1Config.smoke()
backend = BackendConfig()

# 创建序列混合器（Delta Memory / GQA Attention）
delta = create_sequence_mixer(config, SequenceMixer.DELTA, backend)
attention = create_sequence_mixer(config, SequenceMixer.LOCAL_ATTENTION, backend)

# 创建通道混合器（Dense SwiGLU / MoE）
dense = create_channel_mixer(config, ChannelMixer.DENSE, backend)
moe = create_channel_mixer(config, ChannelMixer.MOE, backend)

# 查看后端信息
info = get_backend_info()
# {"backend": "triton", "cuda_available": true, ...}
```

### Triton 组件

| 类/函数 | 说明 |
|---------|------|
| `TritonGatedDeltaMemory` | Triton 加速的 Delta Memory |
| `TritonGQAAttention` | Triton 加速的 GQA 注意力 |
| `TritonRoutedMoE` | Triton 加速的 MoE |
| `MoERouterStats` | MoE 路由平衡统计 |
| `create_triton_delta_memory()` | 工厂函数 |
| `create_triton_gqa_attention()` | 工厂函数 |
| `create_triton_moe()` | 工厂函数 |

### 使用示例

```python
from tepid_h1 import TritonGatedDeltaMemory, TritonGQAAttention, TritonRoutedMoE
from tepid_h1.config import TepidH1Config

config = TepidH1Config.smoke()

# Delta Memory
delta = TritonGatedDeltaMemory(config)
output, state = delta(x, state=None)

# GQA Attention
attn = TritonGQAAttention(config, local_window=128)
output, state = attn(x, state=None)

# MoE
moe = TritonRoutedMoE(config)
output = moe(x)
```

---

## 版本信息

```python
import tepid_h1
print(tepid_h1.__version__)  # "0.2.0"
