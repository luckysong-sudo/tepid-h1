"""Example: Using Hugging Face Hub storage with Tepid-H1."""
from __future__ import annotations

import tempfile
from pathlib import Path

from tepid_h1 import (
    HuggingFaceStorage,
    HuggingFaceStorageConfig,
    TepidH1CausalLM,
    TepidH1Config,
)
from tepid_h1.checkpoint_manager import RemoteCheckpointManager
from tepid_h1.training import WarmupCosineScheduler, causal_lm_train_step, save_checkpoint


def example_basic_usage() -> None:
    """Basic usage example for Hugging Face storage."""
    print("=== Basic HF Storage Example ===")
    print()

    # 1. Configure storage
    config = HuggingFaceStorageConfig(
        repo_id="your-username/tepid-h1-checkpoints",
        token="hf_xxxxx",  # Optional: set HF_TOKEN env var instead
        save_interval = 100,
        max_keep = 5,
    )

    # 2. Create storage adapter
    storage = HuggingFaceStorage(config)

    # 3. Login and ensure repo
    storage.login()
    storage.ensure_repo()

    # 4. Upload model card
    model_card = """---
tags:
  - tepid-h1
  - language-model
  - moe
---

# Tepid-H1 Model

This is a reference implementation of the Tepid-H1 architecture.

## Architecture
- Total parameters: 28B
- Active parameters: 7.7B (MoE)
- Layers: 48
- Context length: 32K

## Training
- Training data: 3T tokens
- Optimizer: AdamW
- Precision: BF16
"""
    storage.upload_model_card(model_card)

    print("Repository configured and model card uploaded.")


def example_training_with_remote_checkpoint() -> None:
    """Example: Training with automatic remote checkpoint upload."""
    print("=== Training with Remote Checkpoints ===")
    print()

    # Setup
    with tempfile.TemporaryDirectory() as tmpdir:
        local_dir = Path(tmpdir) / "checkpoints"

        # Create remote checkpoint manager
        hf_config = HuggingFaceStorageConfig(
            repo_id="your-username/tepid-h1-training",
            save_interval=10,  # Upload every 10 steps
            max_keep=3,
        )

        manager = RemoteCheckpointManager(
            local_dir=local_dir,
            hf_config=hf_config,
            upload_interval=10,
        )

        # Create model
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = WarmupCosineScheduler(optimizer, warmup_steps=2, total_steps=30)

        # Training loop
        for step in range(30):
            # Generate random batch
            input_ids = torch.randint(0, config.vocab_size, (1, 8))
            labels = input_ids.clone()

            # Training step
            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            scheduler.step()

            # Save checkpoint
            checkpoint_path = local_dir / f"checkpoint_step_{step}.pt"
            result = manager.save(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=step,
                metadata={"loss": float(loss)},
            )

            if result.get("uploaded"):
                print(f"Step {step}: Uploaded to {result.get('hf_url')}")
            else:
                print(f"Step {step}: Saved locally only")

        # Get storage info
        info = manager.get_info()
        print(f"\nStorage info: {info}")


def example_load_from_hub() -> None:
    """Example: Loading checkpoint from Hugging Face Hub."""
    print("=== Loading from HF Hub ===")
    print()

    # Setup
    with tempfile.TemporaryDirectory() as tmpdir:
        local_dir = Path(tmpdir) / "checkpoints"

        hf_config = HuggingFaceStorageConfig(
            repo_id="your-username/tepid-h1-training",
        )

        manager = RemoteCheckpointManager(
            local_dir=local_dir,
            hf_config=hf_config,
        )

        # Create model
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        # Load latest checkpoint
        try:
            step, metadata = manager.load(model=model, optimizer=optimizer)
            print(f"Loaded checkpoint from step {step}")
            print(f"Metadata: {metadata}")
        except FileNotFoundError:
            print("No checkpoint found in repository")


if __name__ == "__main__":
    import torch

    # Run examples (commented out to avoid requiring HF token)
    # example_basic_usage()
    # example_training_with_remote_checkpoint()
    # example_load_from_hub()

    print("Examples defined. Uncomment to run.")
    print()
    print("Required environment variables:")
    print("  HF_TOKEN: Your Hugging Face API token")
    print()
    print("Installation:")
    print("  pip install huggingface_hub safetensors")
