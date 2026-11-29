"""
Knowledge Distillation Module Exports.
"""

from .losses import DistillationLoss, FeatureProjector
from .trainer import train_distillation_epoch, train_student_baseline_epoch

