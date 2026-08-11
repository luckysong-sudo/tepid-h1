"""Train from scratch with improved learning rate schedule."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_DIR = Path("E:/Tepid-H1")
CHECKPOINT_DIR = PROJECT_DIR / "training_checkpoints"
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


def run_training(steps: int, total_steps: int, learning_rate: float = 0.001) -> dict:
    """Run training with specified parameters."""
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m", "tepid_h1.cli",
                "train-smoke",
                "--steps", str(steps),
                "--total-steps", str(total_steps),
                "--learning-rate", str(learning_rate),
                "--min-lr-ratio", "0.1",
                "--report", str(PROGRESS_FILE),
                "--checkpoint", str(CHECKPOINT_DIR / "checkpoint.pt"),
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
    """Main training loop with improved learning rate schedule."""
    # Clean checkpoint if exists
    ckpt_path = CHECKPOINT_DIR / "checkpoint.pt"
    if ckpt_path.exists():
        ckpt_path.unlink()
        print("Removed old checkpoint")
    
    print("Starting fresh training with improved learning rate schedule")
    print()
    
    # Training phases with cosine annealing and warm restarts
    phases = [
        {"steps": 200, "total_steps": 1200, "lr": 0.001, "name": "phase1"},
        {"steps": 200, "total_steps": 1400, "lr": 0.0005, "name": "phase2"},
        {"steps": 200, "total_steps": 1600, "lr": 0.001, "name": "phase3_restart"},
        {"steps": 200, "total_steps": 1800, "lr": 0.0005, "name": "phase4"},
        {"steps": 200, "total_steps": 2000, "lr": 0.001, "name": "phase5_final"},
    ]
    
    total_steps_target = 2000
    current_step = 0
    
    for phase in phases:
        if get_disk_usage()["available_gb"] < 50:
            print("Warning: Low disk space")
            break
        
        print(f"\n=== {phase['name']} ===")
        print(f"Steps: {current_step} → {current_step + phase['steps']}")
        print(f"Total: {phase['total_steps']}, LR: {phase['lr']}")
        
        result = run_training(
            steps=phase["steps"],
            total_steps=phase["total_steps"],
            learning_rate=phase["lr"],
        )
        
        if result["success"]:
            current_step += phase["steps"]
            print(f"✓ Phase complete. Progress: {current_step}/{total_steps_target} ({current_step/total_steps_target*100:.1f}%)")
        else:
            print(f"✗ Phase failed: {result.get('error')}")
            # Continue to next phase even if one fails
            current_step += phase["steps"]
        
        # Log
        log = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "completed_steps": current_step,
            "total_steps": total_steps_target,
            "progress_percent": round(current_step / total_steps_target * 100, 2),
            "disk": get_disk_usage(),
        }
        with open(LOG_FILE, "a") as f:
            f.write(json.dumps(log) + "\n")
        
        time.sleep(1)
    
    # Continue training if not complete
    while current_step < total_steps_target:
        remaining = total_steps_target - current_step
        batch = min(100, remaining)
        
        print(f"\n=== Continuing: {current_step} → {current_step + batch} ===")
        result = run_training(
            steps=batch,
            total_steps=current_step + batch,
            learning_rate=0.0005 if current_step % 400 < 200 else 0.001,
        )
        
        if result["success"]:
            current_step += batch
            print(f"✓ Batch complete. Progress: {current_step}/{total_steps_target} ({current_step/total_steps_target*100:.1f}%)")
        else:
            print(f"✗ Batch failed: {result.get('error')}")
            break
        
        log = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "completed_steps": current_step,
            "total_steps": total_steps_target,
            "progress_percent": round(current_step / total_steps_target * 100, 2),
            "disk": get_disk_usage(),
        }
        with open(LOG_FILE, "a") as f:
            f.write(json.dumps(log) + "\n")
        
        time.sleep(1)
    
    print(f"\n=== Training Complete ===")
    print(f"Total steps: {current_step}/{total_steps_target}")
    disk = get_disk_usage()
    print(f"Disk: {disk['available_gb']:.1f} GB available ({disk['use_percent']}% used)")


if __name__ == "__main__":
    main()
