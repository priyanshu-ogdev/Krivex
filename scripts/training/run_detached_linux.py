#!/usr/bin/env python3
"""Immortal Linux / WSL2 background launcher for Krivex SFT DoRA training.

Usage (inside Linux / WSL2):
    python scripts/training/run_detached_linux.py --config training/configs/polish_qwen_image21_lora_a6000_max.yaml
    python scripts/training/run_detached_linux.py --status
    python scripts/training/run_detached_linux.py --stop
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import signal
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOGS_DIR = ROOT / "logs" / "training"
META_FILE = LOGS_DIR / ".sft_dora_linux_job.json"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def cmd_status() -> int:
    if not META_FILE.is_file():
        print("No tracked Linux training job found.")
        return 0
    meta = json.loads(META_FILE.read_text(encoding="utf-8"))
    pid = int(meta.get("pid", 0))
    alive = _pid_alive(pid)
    print(f"PID       : {pid} ({'RUNNING' if alive else 'STOPPED'})")
    print(f"Started   : {meta.get('started_at')}")
    print(f"Config    : {meta.get('config')}")
    print(f"Log File  : {meta.get('log_file')}")
    log_p = Path(meta.get("log_file", ""))
    if log_p.is_file():
        tail = log_p.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        print("--- Tail ---")
        for line in tail:
            print(" ", line)
    return 0


def cmd_stop() -> int:
    if not META_FILE.is_file():
        print("No tracked Linux training job found.")
        return 0
    meta = json.loads(META_FILE.read_text(encoding="utf-8"))
    pid = int(meta.get("pid", 0))
    if not _pid_alive(pid):
        print(f"Process {pid} already stopped.")
        return 0
    os.killpg(os.getpgid(pid), signal.SIGTERM)
    print(f"Sent SIGTERM to process group of PID {pid}.")
    return 0


def cmd_start(config: str, extra: list[str]) -> int:
    if os.name == "nt":
        raise SystemExit("run_detached_linux.py must be executed inside Linux / WSL2, not Windows PowerShell.")

    if META_FILE.is_file():
        old = json.loads(META_FILE.read_text(encoding="utf-8"))
        if _pid_alive(int(old.get("pid", 0))):
            print(f"Job already running (PID {old['pid']}); inspect with --status or stop with --stop.")
            return 1

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"sft_dora_{ts}.log"
    latest_link = LOGS_DIR / "latest_sft_dora.log"
    if latest_link.exists() or latest_link.is_symlink():
        latest_link.unlink()
    latest_link.symlink_to(log_path)

    script = ROOT / "scripts" / "training" / "run_sft_dora_linux.sh"
    cmd = ["bash", str(script), config, *extra]

    with log_path.open("ab") as lf:
        lf.write(f"=== Krivex SFT DoRA Linux Run ({ts} UTC) ===\nCMD: {' '.join(cmd)}\n\n".encode())
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    META_FILE.write_text(
        json.dumps(
            {
                "pid": proc.pid,
                "started_at": ts,
                "config": config,
                "log_file": str(log_path),
                "command": cmd,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Spawned detached Linux training PID={proc.pid}")
    print(f"Follow log: tail -f {log_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="training/configs/polish_qwen_image21_lora_a6000_max.yaml")
    p.add_argument("--status", action="store_true")
    p.add_argument("--stop", action="store_true")
    args, extra = p.parse_known_args(argv)
    if args.status:
        return cmd_status()
    if args.stop:
        return cmd_stop()
    return cmd_start(args.config, extra)


if __name__ == "__main__":
    raise SystemExit(main())
