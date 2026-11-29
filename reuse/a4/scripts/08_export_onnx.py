"""
Deliverable 10: ONNX Export Script.
Converts all trained PyTorch student models, teacher, and NAS model into optimized ONNX format.
Saves to onnx_models/ and verifies model validity via onnx.checker.
"""

import json
import os
import sys
import argparse
import torch
import onnx

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import get_teacher_model, get_student_model
from src.nas.generator import build_network_from_config
from src.utils import get_model_size_mb


MODELS_TO_EXPORT = [
    ("teacher_resnet50", "checkpoints/teacher_resnet50.pt", "onnx_models/teacher_resnet50.onnx", "teacher", 100),
    ("baseline_mobilenet_v2", "checkpoints/baseline_mobilenet_v2.pt", "onnx_models/baseline_mobilenet_v2.onnx", "mobilenet_v2", 100),
    ("distilled_mobilenet_v2", "checkpoints/distilled_mobilenet_v2.pt", "onnx_models/distilled_mobilenet_v2.onnx", "mobilenet_v2", 100),
    ("baseline_squeezenet", "checkpoints/baseline_squeezenet.pt", "onnx_models/baseline_squeezenet.onnx", "squeezenet", 100),
    ("distilled_squeezenet", "checkpoints/distilled_squeezenet.pt", "onnx_models/distilled_squeezenet.onnx", "squeezenet", 100),
    ("baseline_efficientnet_lite0", "checkpoints/baseline_efficientnet_lite0.pt", "onnx_models/baseline_efficientnet_lite0.onnx", "efficientnet_lite0", 100),
    ("distilled_efficientnet_lite0", "checkpoints/distilled_efficientnet_lite0.pt", "onnx_models/distilled_efficientnet_lite0.onnx", "efficientnet_lite0", 100),
    ("nas_best_model", "checkpoints/nas_best_model.pt", "onnx_models/nas_best_model.onnx", "nas", 10),
]


def export_single_model(name, ckpt_path, onnx_path, model_type, num_classes):
    print(f"--> Exporting {name} to ONNX: {onnx_path}")
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)

    if model_type == "teacher":
        model = get_teacher_model(checkpoint_path=ckpt_path if os.path.exists(ckpt_path) else None, num_classes=num_classes)
        res = 32
    elif model_type == "nas":
        cfg_path = "./results/nas_best_architecture.json"
        if os.path.exists(cfg_path):
            with open(cfg_path, "r") as f:
                cfg = json.load(f)
        else:
            cfg = {"depth": 3, "channels": [24, 48, 96], "kernel_size": 3, "block_type": "depthwise_separable", "activation": "relu6", "input_resolution": 32}
        model = build_network_from_config(cfg, num_classes=num_classes)
        if os.path.exists(ckpt_path):
            model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        res = cfg.get("input_resolution", 32)
    else:
        model = get_student_model(model_type, checkpoint_path=ckpt_path if os.path.exists(ckpt_path) else None, num_classes=num_classes)
        res = 32

    model.eval()
    model.to("cpu")

    dummy_input = torch.randn(1, 3, res, res)
    input_names = ["input"]
    output_names = ["output"]
    dynamic_axes = {
        "input": {0: "batch_size"},
        "output": {0: "batch_size"},
    }

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )

    # Verify model with onnx checker
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    size_mb = get_model_size_mb(onnx_path)
    print(f"    [Success] Verified ONNX model ({size_mb:.2f} MB)")
    return size_mb


def main():
    parser = argparse.ArgumentParser(description="Deliverable 10: Export PyTorch Models to ONNX")
    parser.add_argument("--output_dir", type=str, default="./onnx_models", help="Directory for exported ONNX models")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print("\n" + "="*70)
    print("--> [Deliverable 10] Exporting All Student and NAS Models to ONNX Format")
    print("="*70 + "\n")

    summary = []
    for name, ckpt, onnx_p, mtype, nclasses in MODELS_TO_EXPORT:
        size_mb = export_single_model(name, ckpt, onnx_p, mtype, nclasses)
        summary.append((name, onnx_p, size_mb))

    print("\n" + "="*70)
    print("ONNX Export Summary:")
    for name, path, sz in summary:
        print(f"  - {name:30s} -> {path:35s} ({sz:6.2f} MB)")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()

