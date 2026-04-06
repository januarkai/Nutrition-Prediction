# Lazy imports — each model file is only loaded when explicitly requested.
# This avoids hard failures when optional dependencies (e.g. timm) are absent.

__all__ = ["SimpleCNN", "MobileNetV2Nutrition", "ViTNutrition"]


def __getattr__(name):
    if name == "SimpleCNN":
        from model.simple_cnn import SimpleCNN
        return SimpleCNN
    if name == "MobileNetV2Nutrition":
        from model.mobilenetv2_nutrition import MobileNetV2Nutrition
        return MobileNetV2Nutrition
    if name == "ViTNutrition":
        from model.vit_nutrition import ViTNutrition
        return ViTNutrition
    raise AttributeError(f"module 'model' has no attribute {name!r}")
