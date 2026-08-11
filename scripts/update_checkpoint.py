"""Update checkpoint for extended training."""
from __future__ import annotations

import json
import torch
from pathlib import Path

CHECKPOINT_PATH = Path("E:/Tepid-H1/training_checkpoints/checkpoint.pt")
NEW_TOTAL_STEPS = 2000  # Extend to 2000 total steps


def update_checkpoint():
    """Update checkpoint with new total_steps."""
    print(f"Loading checkpoint: {CHECKPOINT_PATH}")
    payload = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    
    # Update scheduler
    scheduler_state = payload.get("scheduler_state", {})
    if scheduler_state:
        old_total = scheduler_state.get("total_steps")
        old_completed = scheduler_state.get("completed_steps")
        scheduler_state["total_steps"] = NEW_TOTAL_STEPS
        scheduler_state["completed_steps"] = old_completed
        print(f"  Scheduler: {old_total} → {NEW_TOTAL_STEPS} steps")
    
    # Update training contract
    metadata = payload.get("metadata", {})
    contract = metadata.get("training_contract", {})
    if contract:
        scheduler_contract = contract.get("scheduler", {})
        if scheduler_contract:
            old_total = scheduler_contract.get("total_steps")
            scheduler_contract["total_steps"] = NEW_TOTAL_STEPS
            print(f"  Contract: {old_total} → {NEW_TOTAL_STEPS} steps")
    
    # Update final_step in metadata
    metadata["final_step"] = NEW_TOTAL_STEPS
    print(f"  Final step: {metadata.get('final_step')}")
    
    # Save updated checkpoint
    torch.save(payload, CHECKPOINT_PATH)
    print(f"\n✓ Checkpoint updated: {CHECKPOINT_PATH}")
    print(f"  New total steps: {NEW_TOTAL_STEPS}")
    print(f"  Ready for extended training")


if __name__ == "__main__":
    update_checkpoint()
