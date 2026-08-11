"""Resume training with improved learning rate schedule."""
from __future__ import annotations

import json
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


def run_training(steps: int, learning_rate: float = 0.0003, min_lr_ratio: float = 0.2) -> dict:
    """Run training with custom learning rate."""
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m", "tepid_h1.cli",
                "train-smoke",
                "--steps", str(steps),
                "--resume",
                "--checkpoint", str(CHECKPOINT_PATH),
                "--learning-rate", str(learning_rate),
                "--min-lr-ratio", str(min_lr_ratio),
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
    """Main training loop with restarts."""
    if not CHECKPOINT_PATH.exists():
        print("No checkpoint found, starting fresh")
        return
    
    print(f"Loaded checkpoint: {CHECKPOINT_PATH}")
    print(f"Resuming with improved learning rate schedule")
    print()
    
    # Training phases - match checkpoint schedule
    phases = [
        {"steps": 100, "lr": 0.001, "min_lr_ratio": 0.1, "warmup_steps": 2, "total_steps": 1100, "name": "phase1"},
        {"steps": 100, "lr": 0.001, "min_lr_ratio": 0.1, "warmup_steps": 2, "total_steps": 1200, "name": "phase2"},
        {"steps": 100, "lr": 0.001, "min_lr_ratio": 0.1, "warmup_steps": 2, "total_steps": 1300, "name": "phase3"},
        {"steps": 100, "lr": 0.001, "min_lr_ratio": 0.1, "warmup_steps": 2, "total_steps": 1400, "name": "phase4"},
    ]
    
    total_steps = sum(p["steps"] for p in phases)
    completed_steps = 0
    
    for phase in phases:
        if get_disk_usage()["available_gb"] < 50:
            print("Warning: Low disk space")
            break
        
        print(f"\n=== {phase['name']} ===")
        print(f"Steps: {completed_steps} → {completed_steps + phase['steps']}")
        print(f"Learning rate: {phase['lr']} → min {phase['lr'] * phase['min_lr_ratio']}")
        
        result = run_training(
            steps=phase["steps"],
            learning_rate=phase["lr"],
            min_lr_ratio=phase["min_lr_ratio"],
        )
        
        if result["success"]:
            completed_steps += phase["steps"]
            print(f"✓ Phase complete. Progress: {completed_steps}/{total_steps} ({completed_steps/total_steps*100:.1f}%)")
        else:
            print(f"✗ Phase failed: {result.get('error')}")
            break
        
        # Log
        log = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "completed_steps": completed_steps,
            "total_steps": total_steps,
            "progress_percent": round(completed_steps / total_steps * 100, 2),
            "disk": get_disk_usage(),
        }
        with open(LOG_FILE, "a") as f:
            f.write(json.dumps(log) + "\n")
        
        time.sleep(1)
    
    print(f"\n=== Training Complete ===")
    print(f"Total steps: {completed_steps}/{total_steps}")
    disk = get_disk_usage()
    print(f"Disk: {disk['available_gb']:.1f} GB available ({disk['use_percent']}% used)")


if __name__ == "__main__":
    main()
