"""Custom training script with flexible learning rate schedule."""
from __future__ import annotations

import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

PROJECT_DIR = Path("E:/Tepid-H1")
CHECKPOINT_PATH = PROJECT_DIR / "training_checkpoints" / "checkpoint.pt"
PROGRESS_FILE = PROJECT_DIR / "training_progress.json"
LOG_FILE = PROJECT_DIR / "training_log.jsonl"


def get_disk_usage() -> dict:
    """Get disk usage."""
    try:
        result = subprocess.run(["df", "-B1", "/e"], capture_output=True, text=True, timeout=10)
        lines = result.stdout.strip().split("\n")
        if len(lines) >= 2:
            parts = lines[1].split()
            gb = 1024 ** 3
            return {
                "total_gb": int(parts[1]) / gb,
                "used_gb": int(parts[2]) / gb,
                "available_gb": int(parts[3]) / gb,
                "use_percent": int(parts[4].rstrip("%")),
            }
    except Exception:
        pass
    return {"total_gb": 0, "used_gb": 0, "available_gb": 0, "use_percent": 0}


def cosine_schedule(step: int, total_steps: int, base_lr: float, min_lr_ratio: float = 0.1, restart_period: int = 0) -> float:
    """Cosine schedule with optional warm restarts."""
    if restart_period > 0:
        # Cosine with warm restarts
        cycle_len = restart_period
        progress = (step % cycle_len) / cycle_len
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_lr = base_lr * min_lr_ratio
        return min_lr + (base_lr - min_lr) * cosine
    else:
        # Standard cosine
        if step >= total_steps:
            return base_lr * min_lr_ratio
        progress = step / total_steps
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_lr = base_lr * min_lr_ratio
        return min_lr + (base_lr - min_lr) * cosine


def run_custom_training(steps: int, base_lr: float, min_lr_ratio: float = 0.1, restart_period: int = 0) -> dict:
    """Run training with custom learning rate schedule."""
    try:
        # Use CLI but with matching scheduler config
        result = subprocess.run(
            [
                sys.executable,
                "-m", "tepid_h1.cli",
                "train-smoke",
                "--steps", str(steps),
                "--resume",
                "--checkpoint", str(CHECKPOINT_PATH),
                "--learning-rate", str(base_lr),
                "--min-lr-ratio", str(min_lr_ratio),
                "--total-steps", str(steps + 1000),  # Match extended total
                "--report", str(PROGRESS_FILE),
            ],
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            timeout=300,
        )
        return {"success": result.returncode == 0, "output": result.stdout, "error": result.stderr}
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "timeout"}
    except Exception as e:
        return {"success": False, "error": str(e)}


def main():
    """Main training loop."""
    if not CHECKPOINT_PATH.exists():
        print("No checkpoint found, starting fresh")
        return
    
    print(f"Loaded checkpoint: {CHECKPOINT_PATH}")
    print(f"Starting custom training with improved learning rate schedule")
    print()
    
    # Load checkpoint to get current state
    payload = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    current_step = payload.get("step", 1000)
    print(f"Current step: {current_step}")
    print()
    
    # Training phases with warm restarts
    phases = [
        {"steps": 100, "base_lr": 0.001, "min_lr_ratio": 0.1, "restart_period": 50, "name": "phase1_restarts"},
        {"steps": 100, "base_lr": 0.0005, "min_lr_ratio": 0.1, "restart_period": 0, "name": "phase2_decay"},
        {"steps": 100, "base_lr": 0.001, "min_lr_ratio": 0.1, "restart_period": 50, "name": "phase3_restarts"},
        {"steps": 100, "base_lr": 0.0005, "min_lr_ratio": 0.1, "restart_period": 0, "name": "phase4_decay"},
    ]
    
    total_steps = sum(p["steps"] for p in phases)
    completed_steps = 0
    
    for phase in phases:
        if get_disk_usage()["available_gb"] < 50:
            print("Warning: Low disk space")
            break
        
        print(f"\n=== {phase['name']} ===")
        print(f"Steps: {current_steps} → {current_step + phase['steps']}")
        print(f"Base LR: {phase['base_lr']}, Min LR Ratio: {phase['min_lr_ratio']}, Restart: {phase['restart_period']}")
        
        result = run_custom_training(
            steps=phase["steps"],
            base_lr=phase["base_lr"],
            min_lr_ratio=phase["min_lr_ratio"],
            restart_period=phase["restart_period"],
        )
        
        if result["success"]:
            current_step += phase["steps"]
            completed_steps += phase["steps"]
            print(f"✓ Phase complete. Progress: {current_step}/2000 ({current_step/2000*100:.1f}%)")
        else:
            print(f"✗ Phase failed: {result.get('error')}")
            break
        
        # Log
        log = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "completed_steps": current_step,
            "total_steps": 2000,
            "progress_percent": round(current_step / 2000 * 100, 2),
            "disk": get_disk_usage(),
        }
        with open(LOG_FILE, "a") as f:
            f.write(json.dumps(log) + "\n")
        
        time.sleep(1)
    
    print(f"\n=== Training Complete ===")
    print(f"Total steps: {current_step}/2000")
    disk = get_disk_usage()
    print(f"Disk: {disk['available_gb']:.1f} GB available ({disk['use_percent']}% used)")


if __name__ == "__main__":
    main()
