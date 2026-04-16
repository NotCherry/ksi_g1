import os
import sys
from pathlib import Path


def default_scene_xml() -> str:
    return str(Path(__file__).resolve().parent / "models" / "scene.xml")


def configure_mujoco_gl(gl_backend: str = "auto") -> str:
    valid_backends = {"auto", "egl", "glfw", "osmesa"}
    if gl_backend not in valid_backends:
        raise ValueError(
            f"Unsupported MuJoCo GL backend: {gl_backend}. Valid options: {sorted(valid_backends)}"
        )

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


def select_torch_device(device: str = "cuda"):
    import torch

    requested = device.lower()
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available. Use --device cpu or --device auto."
            )
        return torch.device("cuda:0")
    raise ValueError(f"Unsupported device: {device}")


def missing_dependency_error(missing: str) -> str:
    return (
        f"Missing dependency: {missing}. Run 'uv sync' and try again. "
        "If you want CPU-only wheels, use 'uv sync --extra cpu'."
    )
