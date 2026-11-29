"""
Deliverable 9: Unified Inference Pipeline for All Trained Student Models and the NAS Model.
Runs test sample inference and displays top predicted classes and confidence scores.
"""

import json
import os
import sys
import argparse
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import get_teacher_model, get_student_model
from src.nas.generator import build_network_from_config
from src.dataset import get_cifar100_loaders, get_cifar10_loaders


MODELS_REGISTRY = {
    "teacher_resnet50": ("checkpoints/teacher_resnet50.pt", "cifar100", "teacher"),
    "baseline_mobilenet_v2": ("checkpoints/baseline_mobilenet_v2.pt", "cifar100", "mobilenet_v2"),
    "baseline_squeezenet": ("checkpoints/baseline_squeezenet.pt", "cifar100", "squeezenet"),
    "baseline_efficientnet_lite0": ("checkpoints/baseline_efficientnet_lite0.pt", "cifar100", "efficientnet_lite0"),
    "distilled_mobilenet_v2": ("checkpoints/distilled_mobilenet_v2.pt", "cifar100", "mobilenet_v2"),
    "distilled_squeezenet": ("checkpoints/distilled_squeezenet.pt", "cifar100", "squeezenet"),
    "distilled_efficientnet_lite0": ("checkpoints/distilled_efficientnet_lite0.pt", "cifar100", "efficientnet_lite0"),
    "nas_best_model": ("checkpoints/nas_best_model.pt", "cifar10", "nas"),
}


def load_model_instance(model_key):
    ckpt_path, dataset_type, arch_type = MODELS_REGISTRY[model_key]

    if arch_type == "teacher":
        model = get_teacher_model(checkpoint_path=ckpt_path if os.path.exists(ckpt_path) else None, num_classes=100)
    elif arch_type == "nas":
        config_path = "./results/nas_best_architecture.json"
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                config = json.load(f)
        else:
            config = {"depth": 3, "channels": [24, 48, 96], "kernel_size": 3, "block_type": "depthwise_separable", "activation": "relu6", "input_resolution": 32}
        model = build_network_from_config(config, num_classes=10)
        if os.path.exists(ckpt_path):
            model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    else:
        model = get_student_model(arch_type, checkpoint_path=ckpt_path if os.path.exists(ckpt_path) else None, num_classes=100)

    model.eval()
    model.to("cpu")
    return model, dataset_type


def run_inference_on_samples(model_key, num_samples=5):
    print(f"\n--- Unified Inference: {model_key.upper()} ---")
    model, dataset_type = load_model_instance(model_key)

    if dataset_type == "cifar100":
        _, test_loader = get_cifar100_loaders(batch_size=num_samples)
    else:
        _, test_loader = get_cifar10_loaders(batch_size=num_samples)

    images, targets = next(iter(test_loader))
    images, targets = images[:num_samples], targets[:num_samples]

    with torch.no_grad():
        outputs = model(images)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        probs = F.softmax(outputs, dim=1)
        top_probs, top_preds = probs.topk(3, dim=1)

    for i in range(num_samples):
        target_idx = targets[i].item()
        pred_idx = top_preds[i][0].item()
        confidence = top_probs[i][0].item() * 100.0
        status = "CORRECT" if pred_idx == target_idx else "INCORRECT"
        print(f"  Sample #{i+1:02d} | Target Class: {target_idx:3d} | Predicted: {pred_idx:3d} ({confidence:5.1f}%) | [{status}]")


def main():
    parser = argparse.ArgumentParser(description="Deliverable 9: Unified Inference Pipeline")
    parser.add_argument("--model", type=str, default="all", choices=["all"] + list(MODELS_REGISTRY.keys()))
    parser.add_argument("--num_samples", type=int, default=5, help="Number of test samples to infer")
    args = parser.parse_args()

    targets = list(MODELS_REGISTRY.keys()) if args.model == "all" else [args.model]

    print("\n" + "="*70)
    print("--> [Deliverable 9] Executing Unified Edge Model Inference Pipeline")
    print("="*70)

    for key in targets:
        run_inference_on_samples(key, num_samples=args.num_samples)

    print("\n" + "="*70)
    print("Inference Pipeline Execution Completed Successfully.")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()

