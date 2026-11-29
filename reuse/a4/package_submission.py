"""
Submission Packaging Script for Edge Computing Assignment 4.
Bundles all deliverables into ROLL-NUM_SECTION.zip according to the course guidelines:
• Combined deliverables folder (no binaries, no exe, no venv, no raw dataset caches)
• Clean zip archive naming: 22i-0541_A.zip
"""

import os
import sys
import zipfile
import argparse


DELIVERABLES = [
    # Documentation & Master Scripts
    "README.md",
    "run_all.py",
    "package_submission.py",
    "technical_report.pdf",
    "documentation.pdf",
    "22i-0541_A.pdf",

    # Source Library Modules
    "src/__init__.py",
    "src/dataset.py",
    "src/utils.py",
    "src/models/__init__.py",
    "src/models/teacher.py",
    "src/models/mobilenet_v2.py",
    "src/models/squeezenet.py",
    "src/models/efficientnet_lite0.py",
    "src/distillation/__init__.py",
    "src/distillation/losses.py",
    "src/distillation/trainer.py",
    "src/nas/__init__.py",
    "src/nas/search_space.py",
    "src/nas/generator.py",
    "src/nas/evaluator.py",
    "src/nas/optimizer.py",

    # Executable Pipeline Scripts (Deliverables 1-12)
    "scripts/01_train_teacher.py",
    "scripts/02_train_baseline_students.py",
    "scripts/03_run_distillation.py",
    "scripts/04_run_nas.py",
    "scripts/05_train_best_nas.py",
    "scripts/06_inference.py",
    "scripts/07_benchmark.py",
    "scripts/08_export_onnx.py",
    "scripts/09_cpu_onnx_inference.py",
    "scripts/10_generate_report.py",

    # Model Checkpoints
    "checkpoints/teacher_resnet50.pt",
    "checkpoints/baseline_mobilenet_v2.pt",
    "checkpoints/baseline_squeezenet.pt",
    "checkpoints/baseline_efficientnet_lite0.pt",
    "checkpoints/distilled_mobilenet_v2.pt",
    "checkpoints/distilled_squeezenet.pt",
    "checkpoints/distilled_efficientnet_lite0.pt",
    "checkpoints/nas_best_model.pt",

    # ONNX Exported Models
    "onnx_models/teacher_resnet50.onnx",
    "onnx_models/baseline_mobilenet_v2.onnx",
    "onnx_models/baseline_squeezenet.onnx",
    "onnx_models/baseline_efficientnet_lite0.onnx",
    "onnx_models/distilled_mobilenet_v2.onnx",
    "onnx_models/distilled_squeezenet.onnx",
    "onnx_models/distilled_efficientnet_lite0.onnx",
    "onnx_models/nas_best_model.onnx",

    # Benchmarking Results & Visual Charts
    "results/benchmark_results.csv",
    "results/nas_search_history.csv",
    "results/nas_best_architecture.json",
    "results/kd_comparison.png",
    "results/edge_deployment_comparison.png",
]


def create_submission_zip(roll_num="22i-0541_A", output_dir="."):
    zip_name = f"{roll_num}.zip"
    zip_path = os.path.join(output_dir, zip_name)

    print(f"=== Creating Submission Archive: {zip_path} ===")
    missing_files = []
    included_files = []

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for rel_path in DELIVERABLES:
            if os.path.exists(rel_path):
                arcname = os.path.join(roll_num, rel_path)
                zipf.write(rel_path, arcname)
                included_files.append(rel_path)
            else:
                missing_files.append(rel_path)

    zip_size_mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"[Success] Submission zip created: {zip_path} ({zip_size_mb:.2f} MB)")
    print(f"Total files included: {len(included_files)} / {len(DELIVERABLES)}")
    if missing_files:
        print(f"Note: {len(missing_files)} optional files not yet present: {missing_files}")

    return zip_path


def main():
    parser = argparse.ArgumentParser(description="Package Assignment 4 submission zip")
    parser.add_argument("--roll_num", type=str, default="22i-0541_A", help="Student Roll Number and Section (e.g. 22i-0541_A)")
    args = parser.parse_args()

    create_submission_zip(roll_num=args.roll_num)


if __name__ == "__main__":
    main()

