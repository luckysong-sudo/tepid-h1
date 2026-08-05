"""Simple training example for Tepid-H1."""
from __future__ import annotations

import torch
from torch import optim

from tepid_h1.config import TepidH1Config
from tepid_h1.modeling import TepidH1CausalLM
from tepid_h1.training import (
    WarmupCosineScheduler,
    causal_lm_train_step,
    save_checkpoint,
)


def main() -> None:
    config = TepidH1Config.smoke()
    model = TepidH1CausalLM(config)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = WarmupCosineScheduler(optimizer, warmup_steps=2, total_steps=10)

    # Generate dummy data
    input_ids = torch.randint(0, config.vocab_size, (2, 16))

    for step in range(10):
        metrics = causal_lm_train_step(model, input_ids, optimizer, max_gradient_norm=1.0)
        scheduler.step()
        print(f"Step {step + 1}: loss={metrics.loss:.4f}, lr={metrics.learning_rate:.6f}")

    # Save checkpoint
    save_checkpoint("checkpoint.pt", model=model, optimizer=optimizer, scheduler=scheduler, step=10)
    print("Checkpoint saved.")


if __name__ == "__main__":
    main()