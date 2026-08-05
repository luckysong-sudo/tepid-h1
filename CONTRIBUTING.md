# Contributing to Tepid-H1

Thank you for your interest in contributing to Tepid-H1!

## Development Setup

### Prerequisites

- Python 3.10+
- Git (for version control)
- pip or uv (for package management)

### Install Development Dependencies

```bash
pip install -e ".[dev]"
```

### Install Pre-commit Hooks

```bash
pre-commit install
```

## Code Style

- All code must pass `ruff` linting
- All code must pass `mypy` type checking
- Line length: 100 characters
- Target Python version: 3.10

```bash
# Run linting
ruff check src/ tests/ examples/

# Run type checking
mypy src/tepid_h1 --ignore-missing-imports

# Run tests
pytest tests/ -q
```

## Testing

### Run All Tests

```bash
pytest tests/ -v --tb=short
```

### Run Specific Test File

```bash
pytest tests/test_model.py -v
```

### Run Tests Without PyTorch

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_*.py'
```

## Commit Messages

Use conventional commits format:

```
feat: add new model layer
fix: correct attention mask shape
docs: update API reference
test: add config validation tests
chore: update dependencies
```

## Pull Request Process

1. Create a feature branch from `main`
2. Make your changes
3. Run tests and linting
4. Update documentation if needed
5. Submit a pull request

## Project Structure

```
tepid-h1/
├── src/tepid_h1/       # Main source code
│   ├── config.py       # Model configuration
│   ├── modeling/       # Model layers and architecture
│   ├── agent/          # Agent runtime and protocols
│   ├── data/           # Data governance and processing
│   ├── evaluation/     # Evaluation frameworks
│   ├── training.py     # Training loop
│   ├── inference.py    # Inference engine
│   └── cli.py          # CLI interface
├── tests/              # Test suite
├── examples/           # Example scripts
├── configs/            # Configuration files
├── docs/               # Documentation
└── .github/workflows/  # CI/CD pipelines
```

## Architecture Guidelines

### Reference Implementations

All experimental operators start as shape-correct, differentiable PyTorch references. Optimized backends may replace them only when:

1. Forward output agrees with the reference within declared dtype-specific tolerance
2. Input and parameter gradients pass numerical comparison
3. Recurrent decode agrees with chunkwise prefill at chunk boundaries
4. Empty, short, ragged and maximum-shape cases pass
5. End-to-end throughput improves on the target topology

### Module Boundaries

- `modeling/`: Core model components (layers, blocks, models)
- `agent/`: Agent runtime protocols and implementations
- `data/`: Data governance, decontamination, tokenizer benchmarks
- `evaluation/`: Retrieval evaluation and backend validation

## Reporting Issues

When reporting issues, please include:

- Python version
- PyTorch version
- Operating system
- Steps to reproduce
- Expected vs actual behavior

## License

By contributing, you agree that your contributions will be licensed under the project's license.