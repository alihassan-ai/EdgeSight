#!/usr/bin/env python3
"""Model compression: PTQ INT8, QAT INT8, pruning, ONNX export.

Reuses techniques from reuse/a3 (PTQ/QAT/pruning) and reuse/a4 (ONNX export).
"""
import torch
import torch.nn as nn
from torch.quantization import quantize_dynamic, get_default_qconfig, prepare_qat, convert
from torch.utils.data import DataLoader
import torch.onnx
from pathlib import Path
from models.student_model import AttentionStudent, count_parameters
from models.train_student import FaceCropDataset

def export_fp32_onnx():
    """Export FP32 model to ONNX."""
    model = AttentionStudent()
    model.load_state_dict(torch.load("models/student_fp32.pth", map_location="cpu"))
    model.eval()

    dummy_input = torch.randn(1, 3, 64, 64)
    output_path = "models/onnx/student_fp32.onnx"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model, dummy_input, output_path,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=13
    )
    print(f"Exported FP32 ONNX: {output_path}")

def ptq_quantize():
    """Post-training quantization (dynamic INT8)."""
    model = AttentionStudent()
    model.load_state_dict(torch.load("models/student_fp32.pth", map_location="cpu"))
    model.eval()

    # Dynamic quantization (simpler for edge)
    quantized_model = quantize_dynamic(model, {nn.Linear, nn.Conv2d}, dtype=torch.qint8)

    torch.save(quantized_model.state_dict(), "models/student_ptq_int8.pth")
    print("PTQ INT8 model saved")

    # Export ONNX (note: quantized models may not export well, use scripting)
    try:
        dummy_input = torch.randn(1, 3, 64, 64)
        torch.onnx.export(
            quantized_model, dummy_input, "models/onnx/student_ptq_int8.onnx",
            input_names=["input"], output_names=["output"],
            opset_version=13
        )
        print("Exported PTQ INT8 ONNX")
    except:
        print("PTQ INT8 ONNX export failed (expected for quantized models)")

def qat_quantize(epochs=5):
    """Quantization-aware training."""
    device = torch.device("cpu")  # QAT typically on CPU
    model = AttentionStudent()
    model.load_state_dict(torch.load("models/student_fp32.pth", map_location="cpu"))

    # QAT setup
    model.qconfig = get_default_qconfig('fbgemm')
    model_prepared = prepare_qat(model)

    # Fine-tune
    dataset = FaceCropDataset(["s1", "s2", "s3"], train=True)
    if len(dataset) == 0:
        print("No data for QAT")
        return

    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    optimizer = torch.optim.Adam(model_prepared.parameters(), lr=0.0001)
    criterion = nn.BCEWithLogitsLoss()

    model_prepared.train()
    for epoch in range(epochs):
        for batch in loader:
            images = batch["image"]
            gt = batch["ground_truth"]

            optimizer.zero_grad()
            logits = model_prepared(images)
            loss = criterion(logits.squeeze(), gt)
            loss.backward()
            optimizer.step()

        print(f"QAT Epoch {epoch+1}/{epochs} done")

    # Convert to quantized
    model_prepared.eval()
    model_quantized = convert(model_prepared)

    torch.save(model_quantized.state_dict(), "models/student_qat_int8.pth")
    print("QAT INT8 model saved")

def prune_model(prune_ratio=0.3):
    """Structured pruning (prune least important filters)."""
    import torch.nn.utils.prune as prune

    model = AttentionStudent()
    model.load_state_dict(torch.load("models/student_fp32.pth", map_location="cpu"))

    # Prune conv layers
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            prune.ln_structured(module, name='weight', amount=prune_ratio, n=2, dim=0)
            prune.remove(module, 'weight')

    torch.save(model.state_dict(), "models/student_pruned.pth")
    print(f"Pruned model saved (ratio={prune_ratio})")

    # Export ONNX
    dummy_input = torch.randn(1, 3, 64, 64)
    torch.onnx.export(
        model, dummy_input, "models/onnx/student_pruned.onnx",
        input_names=["input"], output_names=["output"],
        opset_version=13
    )
    print("Exported pruned ONNX")

if __name__ == "__main__":
    print("Exporting FP32 ONNX...")
    export_fp32_onnx()

    print("\nRunning PTQ INT8...")
    ptq_quantize()

    print("\nRunning QAT INT8...")
    qat_quantize(epochs=5)

    print("\nPruning model...")
    prune_model(prune_ratio=0.3)

    print("\nCompression complete!")
