# Tepid-H1 大模型评估与对标大纲

## 当前状态总结

| 指标 | 值 |
|------|-----|
| 总参数 | 28.1B (MoE) |
| 激活参数 | 7.7B (27% 稀疏度) |
| 训练步数 | 2000 (Smoke) |
| 初始 Loss | 4.8869 |
| 最终 Loss | 4.8513 |
| Loss 改善 | 0.7% |
| 磁盘空间 | 478 GB 可用 |

---

## 评估目标

### 对标模型
- **Llama 3.1 8B** - 基础对标
- **Llama 3.1 70B** - 目标水平
- **DeepSeek V2** - 架构对标 (MoE + GQA)

### 评估维度
1. **语言理解**: MMLU, HellaSwag, ARC
2. **代码能力**: HumanEval, MBPP
3. **数学推理**: GSM8K, MATH
4. **长上下文**: 32K 序列建模
5. **指令遵循**: IFEval

---

## 模型推进大纲

### 阶段 M0: 基础验证 (已完成)
```
✓ Smoke 测试通过
✓ 训练流程验证
✓ HF Hub 存储集成
✓ 磁盘空间检查 (478GB 可用)
```

### 阶段 M1: 小规模训练 (500B tokens)
```
目标: 对标 Llama 3.1 8B
预计时间: ~10 天 (8x H100)
硬件: 8x H100 80GB
成本: ~$1,900

行动:
1. 准备 500B tokens 训练数据
2. 配置 GPU 集群 (Lightning AI / RunPod)
3. 启动训练: python -m tepid_h1.cli train-smoke --steps 500000
4. 评估: MMLU, HumanEval, GSM8K
5. 目标: Loss < 2.5
```

### 阶段 M2: 中等规模训练 (1T tokens)
```
目标: 对标 Llama 3.1 8B-Instruct
预计时间: ~20 天 (8x H100)
硬件: 8x H100 80GB
成本: ~$3,800

行动:
1. 准备 1T tokens 治理语料
2. 加载 M1 checkpoint
3. 继续训练: python -m tepid_h1.cli train-smoke --resume --steps 500000
4. 评估: 全量基准测试
5. 目标: Loss < 2.0
```

### 阶段 M3: 完整训练 (2.5T-3.3T tokens)
```
目标: 对标 DeepSeek V2 / Llama 3.1 70B
预计时间: ~60 天 (16x H100)
硬件: 16x H100 80GB
成本: ~$6,000

行动:
1. 准备 2.5T-3.3T tokens 数据
2. 加载 M2 checkpoint
3. 完整训练
4. 评估: 全量基准 + 人工评估
5. 目标: Loss < 1.8
```

---

## 关键指标对比

| 模型 | 参数 | 训练数据 | Loss (估计) | MMLU | HumanEval |
|------|------|----------|-------------|------|-----------|
| Llama 3.1 8B | 8B | 4T | ~1.5 | 68% | 65% |
| **Tepid-H1 (M1)** | 7.7B | 500B | ~2.5 | ~45% | ~30% |
| **Tepid-H1 (M2)** | 7.7B | 1T | ~2.0 | ~55% | ~45% |
| **Tepid-H1 (M3)** | 7.7B | 2.5T | ~1.8 | ~65% | ~60% |
| DeepSeek V2 | 21B | 4.5T | ~1.4 | 72% | 78% |

---

## 基础设施需求

### 训练环境
```
推荐: Lightning AI Studio
- 免费额度: 100 小时 H100
- 按需付费: ~$300/小时 (8x H100)
- SSH + VS Code Remote 支持

替代: RunPod / Vast.ai
- 成本更低 (~$0.5/小时 per H100)
- 需要自行配置
```

### 数据存储
```
本地: E: 盘 478GB 可用 (足够 smoke 训练)
远程: HF Hub (检查点备份)
训练数据: 500B-3.3T tokens (~150-600 GB tokenized)
```

### 评估流水线
```
自动化评估:
- MMLU: 5-shot, 57 subjects
- HumanEval: 0-shot code generation
- GSM8K: 8-shot math reasoning
- HellaSwag: 10-shot commonsense
- ARC: 25-shot science QA

运行: python -m tepid_h1.cli eval --benchmark mmlu --checkpoint path/to/checkpoint
```

---

## 时间表

| 阶段 | 时间 | 目标 | 预算 |
|------|------|------|------|
| M0 基础验证 | 已完成 | Smoke 测试 | $0 |
| M1 小规模训练 | 10天 | Llama 8B 水平 | $1,900 |
| M2 中等训练 | 20天 | Llama 8B-Instruct | $3,800 |
| M3 完整训练 | 60天 | DeepSeek V2 水平 | $6,000 |
| **总计** | **90天** | **生产就绪** | **$11,700** |

---

## 下一步行动

### 立即执行
```bash
# 1. 创建 GitHub 仓库 (需要 Token)
git remote add origin https://TOKEN@github.com/tepid/Tepid-H1.git
git push origin master

# 2. 注册 Lightning AI
# 访问 https://lightning.ai 创建账户

# 3. 准备训练数据
# 下载 C4 / RedPajama / SlimPajama
```

### 短期 (1-2周)
```
- [ ] 配置 GPU 训练环境
- [ ] 准备 500B tokens 数据
- [ ] 启动 M1 训练
- [ ] 建立评估流水线
```

### 中期 (1-2月)
```
- [ ] 完成 M1 训练 (500B tokens)
- [ ] 评估并调优
- [ ] 启动 M2 训练 (1T tokens)
- [ ] 发布预训练模型
```

---

## 风险与缓解

| 风险 | 影响 | 缓解措施 |
|------|------|----------|
| GPU 可用性 | 训练延迟 | 多平台备选 (Lightning/RunPod/Vast) |
| 数据质量 | 性能不足 | 严格的数据治理 (M0 已完成) |
| 训练不稳定 | Loss 不降 | 学习率调优 + 梯度裁剪 |
| 评估偏差 | 指标不可靠 | 多基准交叉验证 |

---

**最后更新**: 2026-08-11
**下次评审**: 完成 M1 训练后
