# Tepid-H1 质量审计报告

**日期**: 2026-08-08
**运行者**: Agnes (cron job)

## 基线指标

| 指标 | 数值 |
|------|------|
| 测试通过 | 1283 passed |
| 测试跳过 | 56 skipped |
| 运行时间 | ~39s |
| 覆盖率 | 99% (2884 stmts, 10 missed) |
| Ruff | 0 errors |
| Mypy | Success: no issues found (40 source files) |

## 未覆盖代码分析

缺失的10行均为已知不可达/不可测路径：

### 1. modeling/__init__.py (6行)
- 行26, 31-41: Triton懒加载分支
- 原因: Windows环境下Triton不可用，`_HAS_TRITON`永远为False
- 分类: 平台限制，不可测

### 2. cli.py (3行)
- 行396: 防御性断言（governed_corpus/validation_corpus双检查后）
- 行705: unreachable raise（argparse要求有效命令）
- 行709: `__main__`入口

### 3. agent/runtime.py (1行)
- 行128: `raise RuntimeError("unreachable")` — 循环必然返回或抛出异常

## 结论

**无法达到100%覆盖率**，原因：
1. Triton GPU优化代码在CPU/Windows环境不可达
2. 防御性断言/ unreachable分支属于代码防御设计，非运行时路径

## 质量状态

- ✅ 测试数量稳定（1283 passed）
- ✅ 零ruff错误
- ✅ 零mypy错误
- ✅ 99%覆盖率（平台限制，非代码质量问题）
- ✅ 无待修复问题

## 下次审计

建议15分钟后再次运行，检查新增测试或代码变更。
