# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path
from typing import Any

from ultralytics.engine.model import Model
from ultralytics.models import yolo
from ultralytics.nn.tasks import DetectionModel, SegmentationModel


class YOLO(Model):
    """YOLO (You Only Look Once) object detection and instance segmentation model.

    This class is the single entry point for the YOLO26, YOLO11 and YOLOv8 families in this trimmed repository. It
    supports the detection ('detect') and instance segmentation ('segment') tasks only.

    Attributes:
        model: The loaded YOLO model instance.
        task: The task type, either 'detect' or 'segment'.
        overrides: Configuration overrides for the model.

    Methods:
        __init__: Initialize a YOLO model.
        task_map: Map tasks to their corresponding model, trainer, validator, and predictor classes.

    Examples:
        Load a pretrained YOLO26n segmentation model
        >>> model = YOLO("yolo26n-seg.pt")

        Initialize from a YAML configuration
        >>> model = YOLO("ultralytics/cfg/models/26/yolo26-seg.yaml")
    """

    def __init__(self, model: str | Path | Model = "yolo26n.pt", task: str | None = None, verbose: bool = False):
        """Initialize a YOLO model.

        Args:
            model (str | Path | Model): Model name or path to model file, e.g. 'yolo26n-seg.pt', 'yolo26-seg.yaml', or
                an already initialized Model instance.
            task (str, optional): YOLO task specification, either 'detect' or 'segment'. Defaults to auto-detection
                based on the model.
            verbose (bool): Display model info on load.
        """
        super().__init__(model=model, task=task, verbose=verbose)

    @property
    def task_map(self) -> dict[str, dict[str, Any]]:
        """Map head to model, trainer, validator, and predictor classes."""
        return {
            "detect": {
                "model": DetectionModel,
                "trainer": yolo.detect.DetectionTrainer,
                "validator": yolo.detect.DetectionValidator,
                "predictor": yolo.detect.DetectionPredictor,
            },
            "segment": {
                "model": SegmentationModel,
                "trainer": yolo.segment.SegmentationTrainer,
                "validator": yolo.segment.SegmentationValidator,
                "predictor": yolo.segment.SegmentationPredictor,
            },
        }
