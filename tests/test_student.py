"""Test student model loading and inference."""
import torch
import onnxruntime as ort
import numpy as np
from pathlib import Path
from models.student_model import AttentionStudent

def test_model_loads():
    """Test PyTorch model loads."""
    model = AttentionStudent()
    assert model is not None

    # Test forward
    dummy = torch.randn(2, 3, 64, 64)
    output = model(dummy)
    assert output.shape == (2, 1)

def test_onnx_loads():
    """Test ONNX model loads and inference."""
    onnx_path = "models/onnx/student_fp32.onnx"
    if not Path(onnx_path).exists():
        print(f"ONNX model not found: {onnx_path}")
        return

    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

    dummy = np.random.randn(2, 3, 64, 64).astype(np.float32)
    outputs = session.run(None, {"input": dummy})

    assert outputs[0].shape == (2, 1)

def test_pytorch_onnx_agreement():
    """Test PyTorch vs ONNX prediction agreement."""
    model_path = "models/student_fp32.pth"
    onnx_path = "models/onnx/student_fp32.onnx"

    if not Path(model_path).exists() or not Path(onnx_path).exists():
        print("Models not found, skipping agreement test")
        return

    # PyTorch
    model = AttentionStudent()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    # ONNX
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

    # Test
    dummy = np.random.randn(1, 3, 64, 64).astype(np.float32)

    with torch.no_grad():
        pytorch_out = model(torch.from_numpy(dummy)).numpy()

    onnx_out = session.run(None, {"input": dummy})[0]

    # Check close
    assert np.allclose(pytorch_out, onnx_out, atol=1e-5), "PyTorch and ONNX outputs differ"
    print("PyTorch and ONNX outputs match!")
