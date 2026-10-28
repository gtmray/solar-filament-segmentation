"""Neural networks for filament instance segmentation."""

__all__ = ["FilamentUNet", "build_model"]


def __getattr__(name):
    if name == "build_model":
        from .factory import build_model

        return build_model
    if name == "FilamentUNet":
        from .unet import FilamentUNet

        return FilamentUNet
    raise AttributeError(name)
