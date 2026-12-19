from itertools import pairwise

import cv2
import numpy as np
import pytest

from pitch_replay.extract.auto_calibrate import auto_calibrate, fit_centre
from pitch_replay.extract.calibrate_ui import template_lines
from pitch_replay.extract.calibration import validate_calibration
from pitch_replay.extract.homography import project
from pitch_replay.extract.video import VideoReader

SIZE = (1280, 720)
WOOD = (90, 160, 205)  # BGR
# A raised side camera: far touchline near the top, near touchline near the bottom.
CAMERA = cv2.getPerspectiveTransform(
    np.float32([(-8, -10), (8, -10), (8, 10), (-8, 10)]),
    np.float32([(250, 120), (1030, 120), (1270, 700), (10, 700)]),
)
CHECK = np.array([(0, -3), (0, 3), (-3, 0), (3, 0), (0, 0), (0, -10)], float)


def _to_image(P, pts):
    q = np.column_stack((pts, np.ones(len(pts)))) @ P.T
    return q[:, :2] / q[:, 2:]


def _texture():
    # Floor grain in pitch space, so the camera's motion has features to follow.
    rng = np.random.default_rng(0)
    grain = rng.integers(-40, 40, (800, 1200)).astype(np.float32)
    # Scaled to the contrast of real floorboards (a standard deviation of ~13).
    return cv2.GaussianBlur(grain, (0, 0), 2) * 4


def court(P, texture, overlay_text=True):
    """A wooden futsal court seen through P (pitch metres to image pixels)."""
    w, h = SIZE
    # Texture pixel (u, v) is pitch (u / 20 - 30, v / 20 - 20).
    to_pitch = np.array([[1 / 20, 0, -30], [0, 1 / 20, -20], [0, 0, 1]])
    grain = cv2.warpPerspective(texture, P @ to_pitch, SIZE)
    image = np.clip(np.full((h, w, 3), WOOD, np.float32) + grain[..., None], 0, 255)
    image = image.astype(np.uint8)
    # A basketball circle in white: the same shape at the wrong size.
    t = np.linspace(0, 2 * np.pi, 200)
    ring = _to_image(P, np.column_stack((1.8 * np.cos(t), 1.8 * np.sin(t))))
    cv2.polylines(image, [ring.astype(np.int32)], True, (235, 235, 235), 4)
    for line in template_lines(40, 20, "futsal"):
        line = np.asarray(line, float)
        dense = np.vstack([np.linspace(p, q, 40) for p, q in pairwise(line)])
        cv2.polylines(
            image, [_to_image(P, dense).astype(np.int32)], False, (25, 25, 25), 4
        )
    if overlay_text:
        cv2.putText(image, "11/14/2026 16:17:11", (10, 30), 0, 0.9, (255, 255, 255), 2)
    return image


def test_fit_centre_finds_the_dark_futsal_court_not_the_basketball_circle():
    P, score = fit_centre(court(CAMERA, _texture()), 40, 20, "futsal")
    assert score > 0.8
    error = np.linalg.norm(_to_image(P, CHECK) - _to_image(CAMERA, CHECK), axis=1)
    assert error.max() < 4, error


def test_fit_centre_returns_none_without_a_court():
    image = np.full((SIZE[1], SIZE[0], 3), WOOD, np.uint8)
    assert fit_centre(image, 40, 20, "futsal") is None


@pytest.fixture
def panning_clip(tmp_path):
    path = tmp_path / "pan.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, SIZE)
    texture = _texture()
    truth = []
    for f in range(75):
        # The camera pans: the picture slides left 6 px per frame, with a
        # timestamp burnt into the same corner of every frame.
        P = np.array([[1, 0, -6 * f], [0, 1, 0], [0, 0, 1]], float) @ CAMERA
        truth.append(P)
        writer.write(court(P, texture))
    writer.release()
    return path, truth


def test_auto_calibrate_follows_a_panning_camera(panning_clip):
    path, truth = panning_clip
    with VideoReader(path) as reader:
        result = auto_calibrate(reader, 40, 20, "futsal", every_s=1.0)
    c = result.calibration
    assert result.anchor_frame <= 30 and result.line_colour == "dark"
    assert [k.frame for k in c.keyframes] == [0, 30, 60]
    assert result.covered == (0, 60)
    fits = validate_calibration(c)
    for k in c.keyframes:
        image_to_pitch = fits[k.frame].H
        got = project(image_to_pitch, _to_image(truth[k.frame], CHECK))
        assert np.abs(got - CHECK).max() < 0.25, (k.frame, got)


def test_auto_calibrate_explains_a_missing_circle(tmp_path):
    path = tmp_path / "blank.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, SIZE)
    for _ in range(10):
        writer.write(np.full((SIZE[1], SIZE[0], 3), WOOD, np.uint8))
    writer.release()
    with VideoReader(path) as reader, pytest.raises(ValueError, match="centre circle"):
        auto_calibrate(reader, 40, 20, "futsal")
