"""
Master Reproducible Execution Pipeline for Assignment 4:
Executes complete Knowledge Distillation & Neural Architecture Search (NAS) pipeline:
1. Deliverable 1: ResNet-50 Teacher Model Training (CIFAR-100)
2. Deliverable 3: Baseline Students Training without Distillation (MobileNetV2, SqueezeNet, EfficientNet-Lite0)
3. Deliverable 4: Knowledge Distillation Pipeline (Soft + Hard + Feature KD)
4. Deliverables 5-7: Hardware-Aware NAS Search using Optuna
5. Deliverable 8: Train Discovered Best NAS Architecture from Scratch (CIFAR-10)
6. Deliverable 9: Unified Inference Pipeline Verification
7. Deliverable 11: Comprehensive CPU Benchmarking & CSV Generation
8. Deliverable 10: ONNX Export and Verification
9. Deliverable 10: CPU-based Inference via ONNX Runtime
10. Deliverable 12: Publication-Quality PDF Technical Report Generation
"""

import os
import sys
import time
import subprocess
import argparse

# Prefer venv python if running outside venv
VENV_PYTHON = os.path.abspath(os.path.join(os.path.dirname(__file__), "venv/bin/python"))
PYTHON_BIN = VENV_PYTHON if os.path.exists(VENV_PYTHON) else sys.executable


PIPELINE_STEPS = [
    ("Deliverable 1: ResNet-50 Teacher Model", "scripts/01_train_teacher.py"),
    ("Deliverable 3: Baseline Students (No KD)", "scripts/02_train_baseline_students.py"),
    ("Deliverable 4: Knowledge Distillation Pipeline", "scripts/03_run_distillation.py"),
    ("Deliverables 5-7: Hardware-Aware NAS via Optuna", "scripts/04_run_nas.py"),
    ("Deliverable 8: Train Best NAS Model from Scratch", "scripts/05_train_best_nas.py"),
    ("Deliverable 9: Unified Inference Pipeline", "scripts/06_inference.py"),
    ("Deliverable 11: Comprehensive Benchmarking & CSV", "scripts/07_benchmark.py"),
    ("Deliverable 10: ONNX Export", "scripts/08_export_onnx.py"),
    ("Deliverable 10: ONNX Runtime CPU Inference", "scripts/09_cpu_onnx_inference.py"),
    ("Deliverable 12: Technical Report PDF Generator", "scripts/10_generate_report.py"),
]


def execute_step(cmd_args, desc):
    print(f"\n{'='*75}")
    print(f"--> [RUNNING] {desc}")
    print(f"    Command: {' '.join(cmd_args)}")
    print(f"{'='*75}\n")
    t0 = time.time()
    env = dict(os.environ)
    env["MPLCONFIGDIR"] = "/tmp/matplotlib"
    res = subprocess.run(cmd_args, env=env, check=True)
    dt = time.time() - t0
    print(f"\n--> [COMPLETED] {desc} in {dt:.1f}s\n")


def main():
    parser = argparse.ArgumentParser(description="Run complete Knowledge Distillation & NAS Edge Pipeline")
    parser.add_argument("--skip_training", action="store_true", help="Skip re-training models if checkpoints exist")
    parser.add_argument("--nas_trials", type=int, default=15, help="Number of NAS trials")
    args = parser.parse_args()

    total_start = time.time()
    print("===========================================================================")
    print("  EDGE COMPUTING & INTELLIGENT SYSTEMS — ASSIGNMENT # 04 MASTER PIPELINE  ")
    print("  Knowledge Distillation & Hardware-Aware Neural Architecture Search (NAS) ")
    print("===========================================================================")

    for desc, script_path in PIPELINE_STEPS:
        if args.skip_training and script_path in [
            "scripts/01_train_teacher.py",
            "scripts/02_train_baseline_students.py",
            "scripts/03_run_distillation.py",
            "scripts/04_run_nas.py",
            "scripts/05_train_best_nas.py",
        ]:
            print(f"[Skip] Skipping {desc} (--skip_training flag enabled)")
            continue

        cmd = [PYTHON_BIN, "-u", script_path]
        if script_path == "scripts/04_run_nas.py":
            cmd += ["--trials", str(args.nas_trials)]

        execute_step(cmd, desc)

    elapsed = time.time() - total_start
    print("\n" + "="*75)
    print(f"SUCCESS: Complete Assignment 4 Pipeline Finished in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print("All checkpoints, CSV results, plots, ONNX models, and PDF reports ready!")
    print("="*75 + "\n")


if __name__ == "__main__":
    main()

