"""Browser camera capture with front/back and USB device selection."""
from pathlib import Path

from streamlit.components.v1 import declare_component


camera_input = declare_component(
    "microscope_camera", path=str(Path(__file__).with_name("camera_component"))
)
