# Project Deployment & Setup TODO

## Executive Summary: Pipeline Adversarial Audit & Quality Verdict

> [!NOTE]
> **Active Production Job: Sequential Stages 5 & 6 (Recaption + Structure DAG)**
> - **Job PID**: `13004` (Detached Immortal Windows Process, break away from SSH job object)
> - **VLM Server**: Immortal PyTorch + HF Native Server (`native_vlm_server.py`, PID `9872`, port 8000)
> - **Model**: `Qwen/Qwen3.5-9B` (`bfloat16`, 768px resolution)
> - **Target Corpus**: 27,319 safe records (27,947 total evaluated records)
> - **Execution Mode**: Sequential (Step 1: Stage 5 Recaption + OCR Enrichment $\to$ Step 2: Stage 6 Structure DAG)
> - **Resource Utilization ("Sweet Spot")**:
>   - **GPU Power**: 287W / 300W (95.7%)
>   - **GPU VRAM**: 38.8 GB / 48.0 GB (80.8%)
>   - **GPU Compute**: 94% continuous tensor batching
>   - **Host RAM**: 57.6 GB used (100% of 27,947 images pre-loaded resident, 0.00ms NVMe latency)
> - **Log**: `C:\Users\student\Krivex\logs\detached\job_20261105_061216.log`
> - **Strict Invariant**: `excluded_failed = 0` (STRICT ZERO)

---

## Active Operations: Data-Forge Completion & Training Launch Runbook

### Step A: Monitor Real-Time Data-Forge Progress
Connect via SSH to the server (`krivex-gpu` or `Student@100.126.34.68`) and execute the real-time verifier:

```powershell
ssh krivex-gpu
# Or: ssh Student@100.126.34.68 (Password: WarriorEX1*)

cd C:\Users\student\Krivex
.\check_progress.ps1
```

**What this tells you**:
- Process State (`ACTIVE` with PID or `COMPLETED`).
- Total records processed past Stage 2 (dedup / quality / PII / safety).
- Exact breakdown of manifest statuses.
- Stage 10 (VLM Audit Gate) and Stage 12 (Model Data Export) completion status.
- Current GPU VRAM allocation.

To follow the live log stream in real time:
```powershell
Get-Content .\data_krivex\logs\pipeline.jsonl -Wait -Tail 20
```

---

### Step B: How to Know Stage 12 is Completely Done
Stage 12 is finished when **all three** of the following conditions are met:

1. `.\check_progress.ps1` displays:
   ```text
   [OK] Stage 12 (Model Data Export)  : COMPLETE (... pair records exported)
   STAGE 12 IS FULLY COMPLETE! DATASET IS READY FOR TRAINING!
   ```

2. The export manifest exists and is non-empty:
   ```powershell
   Test-Path .\data_krivex\model_data\polish_qwen_image21\manifest.jsonl
   # Returns: True
   ```

3. The detached job log shows exit code 0:
   ```powershell
   Get-Content .\logs\detached\latest.log -Tail 10
   # Returns: [JOB_RUNNER] Completed ... with Exit Code 0
   ```

---

### Step C: Flush & Verify GPU VRAM
Before starting training, the 48 GB RTX 6000 Ada GPU must be completely free (0 MB allocated), so the 45 GB DoRA profile has full headroom:

```powershell
nvidia-smi
```

If any old VLM server or Python process is still holding VRAM:
```powershell
Get-Process -Name python, cmd -ErrorAction SilentlyContinue | Stop-Process -Force
```

---

### Step D: Launch Visual Polish Tier (Qwen-Image-2.1 DoRA) Training
Activate the verified training environment and start training:

#### 1. Activate Conda Environment
```powershell
conda activate krivex
```
*(Python 3.11.18, PyTorch 2.11.0+cu126, Diffusers efe46a5, Accelerate 1.15.0, PEFT 0.21.2)*

#### 2. Launch Production Training (Immortal Detached Mode - Recommended)
*Runs in the background completely decoupled from your SSH session. You can close your laptop.*
```powershell
.\run_training.ps1
```
*(By default uses the Enterprise Max profile: batch 16, accum 2 = effective 32, rank 128 DoRA, fp32 AdamW, peak 45.0 GB VRAM).*

To stream live training loss & steps:
```powershell
Get-Content .\logs\detached\latest.log -Wait -Tail 30
```

#### 3. (Alternative) Launch in Foreground Interactive Mode
*If you want to view progress bars and loss directly in the active terminal window:*
```powershell
.\run_training.ps1 -Interactive
```

---

## Remote Server Infrastructure & Background Execution

### Native Windows Background Execution (nohup & tmux Alternative)
Windows has no built-in `tmux`, and closing an SSH session kills foreground processes. We use a native PowerShell background manager (`scripts/run_detached.ps1`) that runs jobs completely decoupled from the SSH session.

1. **Launch Job in Background**:
   ```powershell
   .\scripts\run_detached.ps1 -Start "python your_task.py" -Log "job.log"
   ```
2. **Stream Live Progress**:
   ```powershell
   .\scripts\run_detached.ps1 -Follow
   ```
3. **Check Job Status**:
   ```powershell
   .\scripts\run_detached.ps1 -Status
   ```
4. **Stop or Terminate Job**:
   ```powershell
   .\scripts\run_detached.ps1 -Stop
   ```

---

## Empirical Stage Audits & Negative Findings Summary

### Stage 2: Deduplication
- **Exact Hash Deduplication (13,476 dropped)**: 100% verified (0.00 mean pixel diff).
- **Semantic Deduplication (65,467 dropped)**: CLIP cosine similarity threshold $\ge 0.95$. Verified high precision on visual templates, with minor false positives on long landing pages (e.g., Abo e-commerce, Crello) that share broad layouts.

### Stage 3: Quality Gate
- **Resolution Exclusions (33,138 dropped for < 256px)**: 100% justified for diffusion training.
- **Aspect Ratio Exclusions (334 dropped for > 2.5:1)**: 100% justified (extreme panoramic banners break aspect bucket allocation).
- **Upper Bound Exclusions (79 dropped for > 4096px)**: 100% justified (prevents CUDA OOM).

### Stage 3.5: Face PII Scrubbing
- **Detection & Zero Bleed**: Verified zero bleed (`max_diff = 0.00` outside detected boxes).
- **Energy Suppression**: 80.5%–91.4% high-frequency energy suppression inside blurred bounding boxes.
- **Negative Critique**: On massive 3840px Figma artboards, the fixed 99px Gaussian kernel only suppressed 61.3% of detail. Adaptive kernel scaling and edge feathering should be used in future iterations.
