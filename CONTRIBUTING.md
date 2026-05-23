# Contributing to MiMo Fine-Tune

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Development Setup

```bash
git clone https://github.com/0xHenz/mimo-finetune.git
cd mimo-finetune
pip install -e ".[dev]"
pre-commit install
```

## Code Style

- We use [Ruff](https://github.com/astral-sh/ruff) for linting and formatting
- Maximum line length: 100 characters
- Type hints are encouraged for all public APIs
- Docstrings follow Google style

## Pull Request Process

1. Fork the repository and create a feature branch from `main`
2. Write tests for any new functionality
3. Ensure all tests pass: `pytest`
4. Run linting: `ruff check . && ruff format --check .`
5. Update documentation if needed
6. Submit a PR with a clear description of changes

## Commit Messages

Follow conventional commits:
- `feat:` New features
- `fix:` Bug fixes
- `docs:` Documentation changes
- `test:` Test additions/changes
- `refactor:` Code refactoring
- `chore:` Maintenance tasks

## Reporting Issues

- Use GitHub Issues for bug reports and feature requests
- Include reproduction steps for bugs
- Specify your environment (Python version, GPU, OS)

## Areas for Contribution

- New fine-tuning methods (DoRA, AdaLoRA, etc.)
- Additional dataset format support
- Benchmark integrations
- Documentation improvements
- Performance optimizations
