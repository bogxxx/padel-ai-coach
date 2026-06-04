"""Ball detector using TrackNet (yastrebksv/TrackNet PyTorch implementation).

Architecture matches https://github.com/yastrebksv/TrackNet exactly so
pretrained weights load without modification. Input: 3 consecutive BGR frames
resized to 640x360. Output: 256-class softmax over flattened 360x640 pixels.

Pretrained weights: download from the Google Drive link in the TrackNet repo
and place at .cache/models/tracknet_weights.pth

ARCH-006: torch is a core dependency.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import torch
import torch.nn as nn

from padel_ai_coach.cv.ball.models import BallDetection

logger = logging.getLogger(__name__)

_MODEL_CACHE = Path(__file__).resolve().parents[4] / ".cache" / "models"
_WEIGHTS_FILENAME = "tracknet_weights.pth"

INPUT_W = 640
INPUT_H = 360


class BallDetector(Protocol):
    """Protocol for ball detection backends."""

    def detect(self, frames: list[np.ndarray]) -> list[BallDetection | None]: ...
    def close(self) -> None: ...


class NullBallDetector:
    """Fallback when no weights are available."""

    def detect(self, frames: list[np.ndarray]) -> list[BallDetection | None]:
        return [None] * len(frames)

    def close(self) -> None:
        pass


# ── TrackNet architecture (exact copy from yastrebksv/TrackNet/model.py) ──


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, pad: int = 1, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=pad, bias=True),
            nn.ReLU(),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BallTrackerNet(nn.Module):
    """TrackNet architecture — encoder-decoder for ball position heatmap."""

    def __init__(self, out_channels: int = 256):
        super().__init__()
        self.out_channels = out_channels

        self.conv1 = _ConvBlock(9, 64)
        self.conv2 = _ConvBlock(64, 64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv3 = _ConvBlock(64, 128)
        self.conv4 = _ConvBlock(128, 128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv5 = _ConvBlock(128, 256)
        self.conv6 = _ConvBlock(256, 256)
        self.conv7 = _ConvBlock(256, 256)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.conv8 = _ConvBlock(256, 512)
        self.conv9 = _ConvBlock(512, 512)
        self.conv10 = _ConvBlock(512, 512)
        self.ups1 = nn.Upsample(scale_factor=2)
        self.conv11 = _ConvBlock(512, 256)
        self.conv12 = _ConvBlock(256, 256)
        self.conv13 = _ConvBlock(256, 256)
        self.ups2 = nn.Upsample(scale_factor=2)
        self.conv14 = _ConvBlock(256, 128)
        self.conv15 = _ConvBlock(128, 128)
        self.ups3 = nn.Upsample(scale_factor=2)
        self.conv16 = _ConvBlock(128, 64)
        self.conv17 = _ConvBlock(64, 64)
        self.conv18 = _ConvBlock(64, out_channels)

        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor, testing: bool = False) -> torch.Tensor:
        batch_size = x.size(0)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.pool1(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.pool2(x)
        x = self.conv5(x)
        x = self.conv6(x)
        x = self.conv7(x)
        x = self.pool3(x)
        x = self.conv8(x)
        x = self.conv9(x)
        x = self.conv10(x)
        x = self.ups1(x)
        x = self.conv11(x)
        x = self.conv12(x)
        x = self.conv13(x)
        x = self.ups2(x)
        x = self.conv14(x)
        x = self.conv15(x)
        x = self.ups3(x)
        x = self.conv16(x)
        x = self.conv17(x)
        x = self.conv18(x)
        out = x.reshape(batch_size, self.out_channels, -1)
        if testing:
            out = self.softmax(out)
        return out


# ── Detector wrapper ──


class TrackNetDetector:
    """TrackNet ball detector using pretrained weights.

    Weights file: .cache/models/tracknet_weights.pth
    Download from: https://drive.google.com/file/d/1XEYZ4myUN7QT-NeBYJI0xteLsvs-ZAOl
    """

    def __init__(
        self,
        model_path: Path | None = None,
        device: str = "cpu",
        confidence_threshold: float = 0.3,
    ):
        self._device = torch.device(device)
        self._threshold = confidence_threshold
        self._model_path = model_path or (_MODEL_CACHE / _WEIGHTS_FILENAME)
        self._model = self._load_model()

    def _load_model(self) -> BallTrackerNet:
        model = BallTrackerNet(out_channels=256)
        if self._model_path.exists():
            state = torch.load(str(self._model_path), map_location=self._device, weights_only=False)
            model.load_state_dict(state)
            logger.info("Loaded TrackNet weights from %s", self._model_path)
        else:
            logger.warning(
                "No pretrained TrackNet weights at %s — ball detection will produce noise. "
                "Download from: https://drive.google.com/file/d/1XEYZ4myUN7QT-NeBYJI0xteLsvs-ZAOl",
                self._model_path,
            )
        model.to(self._device)
        model.eval()
        return model

    def _preprocess(self, frames: list[np.ndarray]) -> torch.Tensor:
        """Resize and stack 3 frames into a 9-channel input tensor."""
        processed = []
        for f in frames[:3]:
            resized = cv2.resize(f, (INPUT_W, INPUT_H))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            processed.append(rgb.astype(np.float32) / 255.0)
        while len(processed) < 3:
            processed.append(processed[-1] if processed else np.zeros((INPUT_H, INPUT_W, 3), dtype=np.float32))
        stacked = np.concatenate(processed, axis=2)  # (H, W, 9)
        tensor = torch.from_numpy(stacked.transpose(2, 0, 1)).unsqueeze(0)  # (1, 9, H, W)
        return tensor.to(self._device)

    def _postprocess(
        self,
        output: torch.Tensor,
        frame_index: int,
        orig_h: int,
        orig_w: int,
    ) -> BallDetection | None:
        """Convert TrackNet output (1, 256, H*W) to ball position."""
        # output shape: (1, 256, H*W) where H*W = 360*640 = 230400
        # Take argmax over the 256 classes for each pixel, then find the
        # pixel with highest confidence
        output = output.squeeze(0)  # (256, H*W)
        softmax = torch.softmax(output, dim=0)  # (256, H*W)

        # The ball is indicated by high activation in non-background classes
        # Background is class 0; ball presence is max over classes 1-255
        ball_probs = softmax[1:, :].max(dim=0)  # max over non-bg classes
        max_prob = float(ball_probs.values.max())

        if max_prob < self._threshold:
            return None

        # Find the pixel with highest ball probability
        best_pixel = int(ball_probs.values.argmax())
        py = best_pixel // INPUT_W
        px = best_pixel % INPUT_W

        # Scale to original frame size
        scale_x = orig_w / INPUT_W
        scale_y = orig_h / INPUT_H

        return BallDetection(
            frame_index=frame_index,
            x=float(px) * scale_x,
            y=float(py) * scale_y,
            confidence=max_prob,
        )

    def detect(self, frames: list[np.ndarray]) -> list[BallDetection | None]:
        if not frames:
            return []
        orig_h, orig_w = frames[-1].shape[:2]
        tensor = self._preprocess(frames)

        with torch.no_grad():
            output = self._model(tensor, testing=False)

        det = self._postprocess(output, len(frames) - 1, orig_h, orig_w)
        results: list[BallDetection | None] = [None] * len(frames)
        if det is not None:
            results[-1] = det
        return results

    def close(self) -> None:
        del self._model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _auto_device() -> str:
    """ARCH-006: GPU-first — use CUDA when available, fall back to CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def create_ball_detector(
    model_path: Path | None = None,
    device: str | None = None,
) -> BallDetector:
    """Factory: create the TrackNet ball detector (ARCH-006: torch is a core dependency).

    Device defaults to CUDA when a GPU is available, CPU otherwise.
    """
    dev = device or _auto_device()
    logger.info("Ball detector device: %s", dev)
    return TrackNetDetector(model_path=model_path, device=dev)
