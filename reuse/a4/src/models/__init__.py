"""
Model Factory and Exports for Teacher and Student Architectures.
"""

from .teacher import CIFAR100ResNet50Teacher, get_teacher_model
from .mobilenet_v2 import CIFAR100MobileNetV2, get_mobilenet_v2
from .squeezenet import CIFAR100SqueezeNet, get_squeezenet
from .efficientnet_lite0 import CIFAR100EfficientNetLite0, get_efficientnet_lite0


def get_student_model(name, checkpoint_path=None, num_classes=100):
    """Unified factory to instantiate student models by name."""
    name_clean = name.lower().replace("-", "_").replace(" ", "")
    if "mobilenet" in name_clean:
        return get_mobilenet_v2(checkpoint_path=checkpoint_path, num_classes=num_classes)
    elif "squeeze" in name_clean:
        return get_squeezenet(checkpoint_path=checkpoint_path, num_classes=num_classes)
    elif "efficient" in name_clean:
        return get_efficientnet_lite0(checkpoint_path=checkpoint_path, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown student architecture: {name}")

