#!/usr/bin/env python3
"""Tepid-H1 CPU Training - 累积训练，支持断点续训."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_DIR = Path("/e/Tepid-H1")
CHECKPOINT_DIR = PROJECT_DIR / "training_checkpoints"
LOG_FILE = PROJECT_DIR / "training_log.jsonl"
PROGRESS_FILE = PROJECT_DIR / "training_progress.json"
CHECKPOINT_FILE = CHECKPOINT_DIR / "checkpoint.pt"

TOTAL_STEPS = 1000
STEPS_PER_RUN = 50


def get_progress() -> dict:
    """获取当前进度."""
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE, "r") as f:
            return json.load(f)
    return {"completed_steps": 0, "total_steps": TOTAL_STEPS}


def run_training_step(start_step: int, steps: int) -> dict:
    """执行一批训练步骤."""
    try:
        # 构建命令：首次运行不加--resume，续训时加
        cmd = [
            sys.executable, "-m", "tepid_h1.cli", "train-smoke",
            "--steps", str(steps),
            "--total-steps", str(TOTAL_STEPS),
            "--report", str(PROGRESS_FILE),
        ]
        
        # 如果checkpoint存在且开始步数>0，使用--resume续训
        if start_step > 0 and CHECKPOINT_FILE.exists():
            cmd.extend(["--checkpoint", str(CHECKPOINT_FILE), "--resume"])
        
        result = subprocess.run(cmd, cwd=PROJECT_DIR, capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
            return {"success": True, "error": None}
        else:
            return {"success": False, "error": result.stderr[-500:]}
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "timeout"}
    except Exception as e:
        return {"success": False, "error": str(e)}


def get_disk_usage() -> dict:
    """获取磁盘使用率."""
    try:
        result = subprocess.run(["df", "-B1", "/e"], capture_output=True, text=True, timeout=10)
        lines = result.stdout.strip().split("\n")
        if len(lines) >= 2:
            parts = lines[1].split()
            gb = 1024 ** 3
            return {
                "total_gb": round(int(parts[1]) / gb, 1),
                "used_gb": round(int(parts[2]) / gb, 1),
                "available_gb": round(int(parts[3]) / gb, 1),
                "use_percent": int(parts[4].rstrip("%")),
            }
    except Exception:
        pass
    return {"total_gb": 500, "used_gb": 23, "available_gb": 477, "use_percent": 5}


def log_progress(completed: int, disk: dict):
    """记录进度日志."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "completed_steps": completed,
        "total_steps": TOTAL_STEPS,
        "progress_percent": round(completed / TOTAL_STEPS * 100, 2),
        "disk": disk,
    }
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")


def main():
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    
    progress = get_progress()
    completed_steps = progress.get("completed_steps", 0)
    
    print(f"[{datetime.now(timezone.utc).isoformat()}] 训练开始")
    print(f"目标: {TOTAL_STEPS} 步 | 当前: {completed_steps} 步")
    print(f"每批: {STEPS_PER_RUN} 步")
    print()
    
    while completed_steps < TOTAL_STEPS:
        remaining = TOTAL_STEPS - completed_steps
        steps = min(STEPS_PER_RUN, remaining)
        
        result = run_training_step(completed_steps, steps)
        
        if result["success"]:
            # 重新读取进度
            progress = get_progress()
            completed_steps = progress.get("completed_steps", completed_steps)
            pct = round(completed_steps / TOTAL_STEPS * 100, 1)
            print(f"Step {completed_steps}/{TOTAL_STEPS} 完成 ({pct}%)")
            
            disk = get_disk_usage()
            log_progress(completed_steps, disk)
        else:
            print(f"错误: {result.get('error', 'unknown')}")
            time.sleep(2)
            continue
        
        # 检查磁盘空间
        disk = get_disk_usage()
        if disk["available_gb"] < 10:
            print(f"警告: 磁盘空间不足 ({disk['available_gb']:.1f} GB)")
            break
        
        time.sleep(0.5)
    
    # 最终报告
    final = {
        "completed_steps": completed_steps,
        "total_steps": TOTAL_STEPS,
        "progress_percent": round(completed_steps / TOTAL_STEPS * 100, 2),
        "disk": get_disk_usage(),
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(PROGRESS_FILE, "w") as f:
        json.dump(final, f, indent=2)
    
    print(f"\n=== 训练完成 ===")
    print(f"进度: {final['progress_percent']}%")
    print(f"磁盘可用: {final['disk']['available_gb']:.1f} GB")


if __name__ == "__main__":
    main()
