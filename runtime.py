import os
import sys
from pathlib import Path


def default_scene_xml() -> str:
    return str(Path(__file__).resolve().parent / "models" / "scene.xml")


def configure_mujoco_gl(gl_backend: str = "auto") -> str:
    if gl_backend != "auto":
        os.environ["MUJOCO_GL"] = gl_backend
    elif "MUJOCO_GL" not in os.environ:
        if sys.platform.startswith("linux"):
            os.environ["MUJOCO_GL"] = "egl"
        else:
            os.environ["MUJOCO_GL"] = "glfw"

    selected = os.environ.get("MUJOCO_GL", "glfw")
    if selected == "egl":
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    elif selected == "osmesa":
        os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

    return selected


def select_torch_device(device: str = "cuda") -> str:
    import torch

    requested = device.lower()
    if requested == "cpu":
        return "cpu"
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available. Use --device cpu or --device auto."
            )
        return "cuda:0"
    raise ValueError(f"Unsupported device: {device}")
