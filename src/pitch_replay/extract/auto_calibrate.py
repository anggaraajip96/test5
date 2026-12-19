"""Calibration without clicks, from the centre circle and the halfway line.

The first usable frame must show the centre circle and the halfway line through
it. They give a homography, refined on the line pixels; feature matches then
follow the camera every few frames, and each keyframe is checked against the
line pixels again. Keyframes stop where the check fails, so the calibration
covers only the part of the clip it can vouch for.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from .calibration import Calibration, Keyframe
from .pitch_model import landmarks

# Line pixels: a thin stroke darker (or lighter) than the floor around it.
HAT_KERNEL = 15
HAT_CONTRAST = 30
DARK_MAX_VALUE = 120
DARK_MAX_SATURATION = 140
LIGHT_MIN_VALUE = 150
LIGHT_MAX_SATURATION = 80

# Centre circle candidates, as fractions of the image size.
MIN_CIRCLE_WIDTH = 0.12
MAX_CIRCLE_WIDTH = 0.9
MIN_CIRCLE_SUPPORT = 0.5
MIN_CIRCLE_RATIO = 0.15
MIN_ARC_WIDTH = 0.04
LINE_GAP_PX = 60
NEAR_PX = 3.0

# Camera following and checking.
STEP_S = 0.5
MIN_MATCHES = 30
MIN_INLIERS = 40
OVERLAY_MOVE_PX = 3.0
OVERLAY_MAX_SPREAD = 0.35
CHECK_PX = 4.0
MIN_CHECK_FRACTION = 0.35
MIN_CHECK_SAMPLES = 40
SEARCH_S = 5.0
WORK_WIDTH = 1920


@dataclass
class AutoCalibrationResult:
    calibration: Calibration
    anchor_frame: int
    covered: tuple[int, int]
    scores: dict[int, float | None]
    line_colour: str
    homographies: dict[int, np.ndarray]  # window frame -> pitch-to-image


def line_mask(image: np.ndarray, colour: str = "dark") -> np.ndarray:
    """1 where a thin line of the given colour crosses the floor."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    value = hsv[..., 2]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (HAT_KERNEL, HAT_KERNEL))
    if colour == "dark":
        hat = cv2.morphologyEx(value, cv2.MORPH_BLACKHAT, kernel)
        keep = (value < DARK_MAX_VALUE) & (hsv[..., 1] < DARK_MAX_SATURATION)
    elif colour == "light":
        hat = cv2.morphologyEx(value, cv2.MORPH_TOPHAT, kernel)
        keep = (value > LIGHT_MIN_VALUE) & (hsv[..., 1] < LIGHT_MAX_SATURATION)
    else:
        raise ValueError(f"line colour must be dark or light, not {colour}")
    return ((hat > HAT_CONTRAST) & keep).astype(np.uint8)


def _ellipse_points(ellipse, n=180):
    (cx, cy), (w, h), angle = ellipse
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a, b, r = w / 2, h / 2, np.deg2rad(angle)
    x, y = a * np.cos(t), b * np.sin(t)
    return np.column_stack(
        (cx + x * np.cos(r) - y * np.sin(r), cy + x * np.sin(r) + y * np.cos(r))
    )


def _support(points, distance):
    h, w = distance.shape
    inside = (
        (points[:, 0] >= 0)
        & (points[:, 0] < w - 1)
        & (points[:, 1] >= 0)
        & (points[:, 1] < h - 1)
    )
    if inside.mean() < 0.8:
        return 0.0
    p = points[inside].astype(int)
    return float((distance[p[:, 1], p[:, 0]] <= NEAR_PX).mean())


def find_centre_circle(mask: np.ndarray):
    """The best-supported wide, flat ellipse in the line mask, or None.

    Long straight lines (the halfway line, posts, wires) are cut out first so
    the circle's arcs separate from them; each arc then grows into an ellipse
    by refitting on every line pixel near it.
    """
    w = mask.shape[1]
    distance = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    every = np.column_stack(np.nonzero(mask)[::-1]).astype(np.float32)
    cut = mask.copy()
    lines = cv2.HoughLinesP(
        mask * 255, 1, np.pi / 360, 80, minLineLength=int(0.15 * w), maxLineGap=12
    )
    for x1, y1, x2, y2 in lines[:, 0] if lines is not None else []:
        cv2.line(cut, (int(x1), int(y1)), (int(x2), int(y2)), 0, 7)
    count, labels = cv2.connectedComponents(cut)
    best = None
    for label in range(1, count):
        part = np.column_stack(np.nonzero(labels == label)[::-1]).astype(np.float32)
        if len(part) < 40 or np.ptp(part[:, 0]) < MIN_ARC_WIDTH * w:
            continue
        ellipse = cv2.fitEllipse(part)
        for _ in range(5):
            near = _near_ellipse(every, ellipse, 6.0)
            if len(near) < 40:
                break
            ellipse = cv2.fitEllipse(near)
        _, (ew, eh), angle = ellipse
        major, minor = max(ew, eh), min(ew, eh)
        tilt = angle if ew >= eh else angle - 90
        tilt = (tilt + 90) % 180 - 90
        if not (
            MIN_CIRCLE_WIDTH * w <= major <= MAX_CIRCLE_WIDTH * w
            and MIN_CIRCLE_RATIO <= minor / major <= 0.95
            and abs(tilt) <= 30
        ):
            continue
        support = _support(_ellipse_points(ellipse), distance)
        if support >= MIN_CIRCLE_SUPPORT and (best is None or support > best[1]):
            best = (ellipse, support)
    return best


def _near_ellipse(points, ellipse, tol):
    (cx, cy), (w, h), angle = ellipse
    r = np.deg2rad(angle)
    d = points - (cx, cy)
    x = d[:, 0] * np.cos(r) + d[:, 1] * np.sin(r)
    y = -d[:, 0] * np.sin(r) + d[:, 1] * np.cos(r)
    a, b = max(w / 2, 1e-6), max(h / 2, 1e-6)
    radial = np.sqrt((x / a) ** 2 + (y / b) ** 2)
    return points[np.abs(radial - 1) * min(a, b) < tol]


def find_halfway(mask: np.ndarray, ellipse):
    """The line through the circle's middle with most line pixels, or None.

    Returned as a point and a unit direction in the image.
    """
    (cx, cy), (ew, eh), _ = ellipse
    size = max(ew, eh)
    distance = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    h, w = mask.shape
    best = None
    # The projected centre lies inside the ellipse, near its middle.
    for dx in np.linspace(-0.15, 0.15, 7) * size:
        for dy in np.linspace(-0.15, 0.15, 5) * min(ew, eh):
            for angle in np.deg2rad(np.arange(30, 151, 1.5)):
                u = np.array([np.cos(angle), np.sin(angle)])
                t = np.linspace(-1.2 * size, 1.2 * size, 240)
                points = np.array([cx + dx, cy + dy]) + t[:, None] * u
                inside = (
                    (points[:, 0] >= 0)
                    & (points[:, 0] < w - 1)
                    & (points[:, 1] >= 0)
                    & (points[:, 1] < h - 1)
                )
                p = points[inside].astype(int)
                if len(p) < 60:
                    continue
                score = float((distance[p[:, 1], p[:, 0]] <= 2.0).mean())
                if best is None or score > best[0]:
                    best = (score, np.array([cx + dx, cy + dy]), u)
    if best is None or best[0] < 0.5:
        return None
    return best[1], best[2]


def _line_ellipse(point, direction, ellipse):
    """Where a line crosses an ellipse: two points, ordered top to bottom."""
    (cx, cy), (w, h), angle = ellipse
    r = np.deg2rad(angle)
    rot = np.array([[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]])
    p = rot @ (point - (cx, cy))
    d = rot @ direction
    a, b = w / 2, h / 2
    qa = (d[0] / a) ** 2 + (d[1] / b) ** 2
    qb = 2 * (p[0] * d[0] / a**2 + p[1] * d[1] / b**2)
    qc = (p[0] / a) ** 2 + (p[1] / b) ** 2 - 1
    disc = qb**2 - 4 * qa * qc
    if disc <= 0:
        return None
    ts = [(-qb - np.sqrt(disc)) / (2 * qa), (-qb + np.sqrt(disc)) / (2 * qa)]
    hits = sorted((point + t * direction for t in ts), key=lambda q: q[1])
    return hits


def _tangent_points(ellipse, direction):
    """Points of the ellipse whose tangent is parallel to the direction, left first."""
    pts = _ellipse_points(ellipse, 720)
    tangents = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    cross = np.abs(tangents[:, 0] * direction[1] - tangents[:, 1] * direction[0])
    normal = np.array([-direction[1], direction[0]])
    side = (pts - pts.mean(axis=0)) @ normal
    left = pts[np.argmin(np.where(side < 0, cross, np.inf))]
    right = pts[np.argmin(np.where(side > 0, cross, np.inf))]
    return sorted([left, right], key=lambda q: q[0])


def _template_samples(length, width, kind, spacing=0.2):
    from .calibrate_ui import template_lines

    samples = []
    for line in template_lines(length, width, kind):
        line = np.asarray(line, float)
        for p, q in pairwise(line):
            n = max(2, int(np.linalg.norm(q - p) / spacing))
            samples.append(np.linspace(p, q, n))
    return np.vstack(samples)


def _centre_samples(radius, half_width, spacing=0.2):
    t = np.linspace(0, 2 * np.pi, int(2 * np.pi * radius / spacing), endpoint=False)
    circle = np.column_stack((radius * np.cos(t), radius * np.sin(t)))
    y = np.linspace(-half_width, half_width, int(2 * half_width / spacing))
    return np.vstack((circle, np.column_stack((np.zeros_like(y), y))))


def _to_image(P, pitch_points):
    q = np.column_stack((pitch_points, np.ones(len(pitch_points)))) @ P.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[:, :2] / q[:, 2:], q[:, 2] > 0


def _inside(xy, ahead, shape):
    h, w = shape
    return (
        ahead
        & (xy[:, 0] >= 0)
        & (xy[:, 0] < w - 1)
        & (xy[:, 1] >= 0)
        & (xy[:, 1] < h - 1)
    )


def check(P, distance, samples):
    """Share of projected line samples within CHECK_PX of a line pixel."""
    xy, ahead = _to_image(P, samples)
    inside = _inside(xy, ahead, distance.shape)
    if inside.sum() < MIN_CHECK_SAMPLES:
        return None
    p = xy[inside].astype(int)
    return float((distance[p[:, 1], p[:, 0]] <= CHECK_PX).mean())


def refine(P, distance, samples, stages=(12.0, 6.0, 3.0)):
    """Move the pitch-to-image homography onto the nearest line pixels.

    Distances are read with bilinear interpolation, so small moves of the
    homography change the residuals and the solver can follow them.
    """
    quad = np.float32([(-3, -3), (3, -3), (3, 3), (-3, 3)])

    def homography(z):
        H = cv2.getPerspectiveTransform(quad, z.reshape(4, 2).astype(np.float32))
        return H / H[2, 2]

    def residuals(z, cap):
        xy, ahead = _to_image(homography(z), samples)
        inside = _inside(xy, ahead, distance.shape)
        r = np.full(len(samples), cap)
        r[inside] = np.minimum(
            map_coordinates(distance, xy[inside, ::-1].T, order=1), cap
        )
        return r

    z = _to_image(P, quad)[0].ravel()
    for cap in stages:
        z = least_squares(
            residuals,
            z,
            args=(cap,),
            diff_step=1e-4,
            loss="soft_l1",
            f_scale=max(cap / 3, 1.0),
        ).x
    return homography(z)


def _slide(P, radius, s):
    """Move the camera along the halfway line while keeping the circle in place.

    The circle and a diameter leave exactly this one projective freedom.
    """
    T = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cosh(s), radius * np.sinh(s)],
            [0.0, np.sinh(s) / radius, np.cosh(s)],
        ]
    )
    Q = P @ T
    return Q / Q[2, 2]


def _line_end(distance, start, direction, max_gap=LINE_GAP_PX):
    """Last line pixel walking from ``start`` along ``direction``, or None.

    Gaps up to ``max_gap`` (players, posts) are crossed. None if the line runs
    out of the image, since then its true end is not seen.
    """
    h, w = distance.shape
    last, gap, p = None, 0, np.asarray(start, float)
    step = direction / np.linalg.norm(direction)
    while 0 <= p[0] < w - 1 and 0 <= p[1] < h - 1:
        if map_coordinates(distance, [[p[1]], [p[0]]], order=1)[0] <= 2.0:
            last, gap = p.copy(), 0
        else:
            gap += 1
            if gap > max_gap:
                break
        p = p + step
    else:
        return None
    if last is None:
        return None
    margin = 15
    if not (margin <= last[0] < w - margin and margin <= last[1] < h - margin):
        return None
    return last


def _settle_depth(P, distance, samples, radius, half_width):
    """The slide along the halfway line that puts its painted end on a touchline.

    The halfway line is painted from touchline to touchline, so where it stops
    in the image is (0, -half_width) or (0, half_width). Without a visible end,
    the slide that best fits the other pitch lines is used.
    """
    slides = np.linspace(-1.2, 1.2, 241)
    ends = []
    # The far end first: from a raised camera the near touchline is often out
    # of view, and the near half of the line is the one hidden by posts and
    # players in front of the camera, which would fake an end.
    for sign in (-1, 1):
        inner, outer = _to_image(
            P, np.array([(0.0, sign * radius), (0.0, sign * (radius + 1))])
        )[0]
        end = _line_end(distance, outer, outer - inner)
        if end is not None:
            ends = [(sign, end)]
            break
    if ends:
        best = None
        for s in slides:
            Q = _slide(P, radius, s)
            error = sum(
                np.linalg.norm(
                    _to_image(Q, np.array([(0.0, sign * half_width)]))[0][0] - end
                )
                for sign, end in ends
            )
            if np.isfinite(error) and (best is None or error < best[0]):
                best = (error, Q)
        if best is not None:
            return best[1]
    best = None
    for s in slides:
        Q = _slide(P, radius, s)
        xy, ahead = _to_image(Q, samples)
        inside = _inside(xy, ahead, distance.shape)
        if inside.sum() < MIN_CHECK_SAMPLES:
            continue
        r = np.minimum(map_coordinates(distance, xy[inside, ::-1].T, order=1), 10.0)
        if best is None or float(np.mean(r)) < best[0]:
            best = (float(np.mean(r)), Q)
    return P if best is None else best[1]


def fit_centre(image, length, width, kind="futsal", colour="dark"):
    """Pitch-to-image homography from the centre circle and halfway line."""
    from ..pitch import pitch_spec

    radius = pitch_spec(kind).centre_radius
    mask = line_mask(image, colour)
    found = find_centre_circle(mask)
    if found is None:
        return None
    ellipse, _ = found
    halfway = find_halfway(mask, ellipse)
    if halfway is None:
        return None
    point, direction = halfway
    hits = _line_ellipse(point, direction, ellipse)
    if hits is None:
        return None
    top, bottom = hits
    left, right = _tangent_points(ellipse, direction)
    image_pts = np.float32([top, bottom, left, right])
    pitch_pts = np.float32([(0, -radius), (0, radius), (-radius, 0), (radius, 0)])
    P = cv2.getPerspectiveTransform(pitch_pts, image_pts)
    P /= P[2, 2]
    distance = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    centre = _centre_samples(radius, width / 2)
    P = refine(P, distance, centre)
    everything = _template_samples(length, width, kind)
    P = _settle_depth(P, distance, everything, radius, width / 2)
    return P, check(P, distance, centre)


def _features(sift, image):
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return sift.detectAndCompute(grey, None)


def _step_homography(matcher, a, b):
    (ka, da), (kb, db) = a, b
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return None, 0
    pairs = [
        m
        for m, n in (p for p in matcher.knnMatch(da, db, k=2) if len(p) == 2)
        if m.distance < 0.75 * n.distance
    ]
    if len(pairs) < MIN_MATCHES:
        return None, len(pairs)
    src = np.float32([ka[m.queryIdx].pt for m in pairs])
    dst = np.float32([kb[m.trainIdx].pt for m in pairs])
    # Burnt-in overlays (timestamps, logos) do not move with the camera and
    # would vote for a still camera. Drop matches that stay put when most of
    # the picture moves, or when they sit in one small patch while the rest
    # moves: a camera that really stands still keeps matches still all over.
    moved = np.linalg.norm(dst - src, axis=1)
    still = moved <= 0.5
    if still.any() and (~still).sum() >= MIN_MATCHES:
        extent = np.ptp(src, axis=0) + 1
        patch = np.all(np.ptp(src[still], axis=0) < OVERLAY_MAX_SPREAD * extent)
        if patch or np.median(moved) > OVERLAY_MOVE_PX:
            src, dst = src[~still], dst[~still]
    if len(src) < MIN_MATCHES:
        return None, len(src)
    G, inliers = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 2.0, maxIters=5000)
    if G is None:
        return None, 0
    return G / G[2, 2], int(inliers.sum())


def _follow(matcher, a, b, P, features):
    """Pitch-to-image homography at frame b from the one at frame a.

    A step with too few inlier matches (a fast pan) is split into shorter ones.
    """
    G, inliers = _step_homography(matcher, features(a), features(b))
    if G is not None and inliers >= MIN_INLIERS:
        Q = G @ P
        return Q / Q[2, 2]
    if abs(b - a) <= 2:
        return None
    middle = (a + b) // 2
    half = _follow(matcher, a, middle, P, features)
    return None if half is None else _follow(matcher, middle, b, half, features)


def auto_calibrate(
    reader,
    length: float,
    width: float,
    kind: str = "futsal",
    every_s: float = 2.0,
    line_colour: str = "auto",
    progress=None,
) -> AutoCalibrationResult:
    """Keyframes every ``every_s`` seconds for as long as the fit holds."""
    fps, n = reader.info.fps, reader.info.n_frames
    # Line widths, kernels and thresholds are tuned for 1080p; larger video is
    # analysed at that size and the homographies scaled back.
    scale = min(1.0, WORK_WIDTH / reader.info.width)

    def read(f):
        image = reader.read(f)
        if scale == 1.0:
            return image
        return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    # Dark lines first: in a multi-sport hall the futsal court is usually the
    # one painted dark, and the light circle and halfway line of basketball
    # would fit just as well at the wrong size.
    colours = ("dark", "light") if line_colour == "auto" else (line_colour,)
    anchor = None
    search = range(0, min(n, int(SEARCH_S * fps) + 1), max(1, round(fps / 2)))
    for colour in colours:
        for f in search:
            fit = fit_centre(read(f), length, width, kind, colour)
            if fit is not None and fit[1] is not None and fit[1] >= MIN_CHECK_FRACTION:
                anchor = (f, fit[0], fit[1], colour)
                break
        if anchor is not None:
            break
    if anchor is None:
        raise ValueError(
            "no centre circle with a halfway line found in the first "
            f"{SEARCH_S:g} s; start the clip where both are visible"
        )
    start, P0, _, colour = anchor
    step = max(1, round(STEP_S * fps))
    key_every = max(step, round(every_s * fps / step) * step)
    frames = sorted(set(range(start % step, n, step)) | {start})
    sift = cv2.SIFT_create(4000)
    matcher = cv2.BFMatcher()
    samples = _template_samples(length, width, kind)
    from ..pitch import pitch_spec

    centre = _centre_samples(pitch_spec(kind).centre_radius, width / 2)
    P = {start: P0}
    scores = {}
    covered = [start, start]
    cache = {}

    def features(f):
        if f not in cache:
            if len(cache) > 64:
                cache.clear()
            cache[f] = _features(sift, read(f))
        return cache[f]

    for direction in (1, -1):
        i = frames.index(start)
        while 0 <= i + direction < len(frames):
            f = frames[i + direction]
            # The step maps the frame we come from onto this one, either way.
            candidate = _follow(matcher, frames[i], f, P[frames[i]], features)
            if candidate is None:
                break
            if f % key_every == 0:
                image = read(f)
                mask = line_mask(image, colour)
                distance = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
                score = check(candidate, distance, centre)
                if score is None:
                    score = check(candidate, distance, samples)
                if score is not None and score < MIN_CHECK_FRACTION:
                    break
                scores[f] = score
            P[f] = candidate
            covered[0 if direction == -1 else 1] = f
            i += direction
            if progress:
                progress("following the camera", len(P), len(frames))
    # Back to source-video pixels.
    to_source = np.diag([1 / scale, 1 / scale, 1.0])
    P = {f: to_source @ H / (to_source @ H)[2, 2] for f, H in P.items()}
    table = landmarks(length, width, kind)
    keyframes = []
    h, w = reader.info.height, reader.info.width
    # Keyframes on a fixed grid from the start of the clip, plus either end
    # of the fit when it stops well away from a grid frame.
    grid = [f for f in sorted(P) if f % key_every == 0]
    chosen = set(grid)
    for end in covered:
        if not grid or min(abs(end - g) for g in grid) > key_every // 2:
            chosen.add(end)
    for f in sorted(chosen):
        points = {}
        seen = set()
        for name, xy in table.items():
            if tuple(xy) in seen:
                continue
            q, ahead = _to_image(P[f], np.array([xy], float))
            x, y = q[0]
            if ahead[0] and -0.5 * w <= x <= 1.5 * w and -0.5 * h <= y <= 1.5 * h:
                seen.add(tuple(xy))
                points[name] = (round(float(x), 1), round(float(y), 1))
        # Calibration files hold source-video frames, like the click tool's.
        keyframes.append(Keyframe(int(f) + reader.first, points, list(points)))
    calibration = Calibration(
        str(reader.path.resolve()), fps, length, width, keyframes, kind
    )
    return AutoCalibrationResult(
        calibration, start, (covered[0], covered[1]), scores, colour, P
    )


def overlay(image, P, length, width, kind="futsal"):
    """The image with the fitted pitch lines drawn on it."""
    from .calibrate_ui import template_lines

    out = image.copy()
    for line in template_lines(length, width, kind):
        line = np.asarray(line, float)
        dense = np.vstack([np.linspace(p, q, 30) for p, q in pairwise(line)])
        xy, ahead = _to_image(P, dense)
        for i in range(len(xy) - 1):
            if ahead[i] and ahead[i + 1] and np.all(np.abs(xy[i : i + 2]) < 1e5):
                cv2.line(
                    out,
                    tuple(int(v) for v in xy[i]),
                    tuple(int(v) for v in xy[i + 1]),
                    (255, 0, 255),
                    3,
                )
    return out


def contact_sheet(reader, result, columns=4, tile=(480, 270)):
    """Keyframes with the fitted lines drawn, for a quick visual check."""
    c = result.calibration
    tiles = []
    for k in c.keyframes:
        f = k.frame - reader.first
        image = overlay(
            reader.read(f),
            result.homographies[f],
            c.pitch_length,
            c.pitch_width,
            c.pitch,
        )
        size = image.shape[1] / 1280  # readable once shrunk to a tile
        cv2.putText(
            image,
            f"{k.frame / c.fps:.1f}s",
            (int(20 * size), int(60 * size)),
            cv2.FONT_HERSHEY_SIMPLEX,
            size * 2,
            (0, 0, 255),
            max(2, int(4 * size)),
        )
        tiles.append(cv2.resize(image, tile))
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)]
    return np.vstack(rows)


__all__ = ["auto_calibrate", "contact_sheet", "fit_centre", "line_mask", "overlay"]
