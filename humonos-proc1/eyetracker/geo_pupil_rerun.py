#!/usr/bin/env python3
"""
Geometric Pupil Detector → Rerun
---------------------------------
Streams scene + Pupil Labs IR eye cameras through a fast multi-stage
geometric pupil detection pipeline and visualises everything in Rerun.

Detection pipeline (per IR eye frame):
  1. CLAHE contrast enhancement
  2. Glint masking (IR reflections replaced by local mean)
  3. Dynamic dark-region threshold → morphological cleanup
  4. Contour scoring (circularity × darkness × size fit)
  5. Canny edge extraction inside the dark-region mask
  6. cv2.fitEllipseAMS on edge points → sub-pixel accurate ellipse
  7. Geometric validation (aspect ratio, size bounds)
  8. Temporal EMA smoothing for jitter-free output
  9. Confidence score logged to Rerun time-series

Haar cascade on scene camera:
  - Face ROI → eye sub-ROI → same geometric detector applied inside ROI

Usage:
    sudo python3 eyetracker/geo_pupil_rerun.py
    sudo python3 eyetracker/geo_pupil_rerun.py --calibrate
    sudo python3 eyetracker/geo_pupil_rerun.py --load-cal
    sudo python3 eyetracker/geo_pupil_rerun.py --scene 1
    sudo python3 eyetracker/geo_pupil_rerun.py --exposure 64 --no-scene
    sudo python3 eyetracker/geo_pupil_rerun.py --single

Gaze calibration:
    1. Run with --calibrate: a fullscreen 5×5 dot grid appears.
    2. Look at each red dot, then press SPACE to collect samples (~2 s).
    3. Press R to redo the previous point.  ESC to abort.
    4. On completion the calibration is saved to geo_gaze_cal.pkl.
    5. Next runs: --load-cal to load and stream gaze in real-time.

Keys: q / ESC = quit
      c       = start calibration
      + / -   = exposure ±5        (selected IR cam)
      g / G   = gamma  ±10         (selected IR cam)
      a       = toggle auto-exposure
      m / M   = cycle resolution mode
      1 / 2   = select cam 0 / 1
      l / r   = flip left / right eye
      f       = flip both
      d       = toggle detection debug overlay
      0–9     = exposure preset
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import io as _io
import math
import os
import pickle
import select
import sys
import termios
import threading
import time
import tty
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

try:
    # These must be set before pygame.init() — fix macOS fullscreen + keyboard events
    os.environ.setdefault("SDL_VIDEO_ALLOW_SCREENSAVER",    "1")
    os.environ.setdefault("SDL_VIDEO_MAC_FULLSCREEN_SPACES", "0")
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

try:
    from sklearn.linear_model import LinearRegression, RidgeCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# ArUco marker detection for scene-camera screen localisation
try:
    if hasattr(cv2, 'aruco') or True:  # import cv2 first, check below
        pass
    _ARUCO_DICT_ID = None  # resolved after cv2 import
    ARUCO_AVAILABLE = False   # set after cv2 import
except Exception:
    ARUCO_AVAILABLE = False

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

# ── ArUco initialisation (after cv2 is available) ────────────────────────────
try:
    _ARUCO_DICT   = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    _ARUCO_PARAMS = cv2.aruco.DetectorParameters()
    # OpenCV 4.7+ uses ArucoDetector class; older API uses detectMarkers directly
    if hasattr(cv2.aruco, 'ArucoDetector'):
        _ARUCO_DETECTOR = cv2.aruco.ArucoDetector(_ARUCO_DICT, _ARUCO_PARAMS)
        def _aruco_detect(gray):
            return _ARUCO_DETECTOR.detectMarkers(gray)
    else:
        def _aruco_detect(gray):
            return cv2.aruco.detectMarkers(gray, _ARUCO_DICT,
                                           parameters=_ARUCO_PARAMS)
    ARUCO_AVAILABLE = True
except Exception:
    ARUCO_AVAILABLE = False
    def _aruco_detect(gray):
        return [], None, []

try:
    import uvc
    PUPIL_AVAILABLE = True
except ImportError:
    PUPIL_AVAILABLE = False
    print("WARNING: uvc not installed — Pupil IR cameras disabled.")

# ─────────────────────────────────────────────────────────────────────────────
# Rolling FPS counter
# ─────────────────────────────────────────────────────────────────────────────

class FpsCounter:
    """Sliding-window FPS counter.  Call tick() every frame, read .fps."""

    def __init__(self, window: int = 30):
        self._ts: Deque[float] = collections.deque(maxlen=window)

    def tick(self) -> float:
        self._ts.append(time.perf_counter())
        if len(self._ts) < 2:
            return 0.0
        elapsed = self._ts[-1] - self._ts[0]
        self.fps = (len(self._ts) - 1) / elapsed if elapsed > 0 else 0.0
        return self.fps

    @property
    def fps(self) -> float:
        return self.__dict__.get("_fps", 0.0)

    @fps.setter
    def fps(self, v: float) -> None:
        self._fps = v


ROTATE_MAP = {
    "cw":  cv2.ROTATE_90_CLOCKWISE,
    "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE,
    "180": cv2.ROTATE_180,
}

# ─────────────────────────────────────────────────────────────────────────────
# Detection result
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PupilResult:
    """Detected pupil in one frame."""
    center:     Tuple[float, float]   = (0.0, 0.0)
    axes:       Tuple[float, float]   = (0.0, 0.0)   # (semi-minor, semi-major) px
    angle_deg:  float                 = 0.0
    diameter:   float                 = 0.0           # mean axis × 2, px
    confidence: float                 = 0.0           # 0..1
    detected:   bool                  = False

    @property
    def ellipse(self):
        """cv2-style ellipse tuple ((cx,cy),(w,h),angle) or None if not detected."""
        if not self.detected:
            return None
        b, a = self.axes   # semi-minor, semi-major
        return (self.center, (b * 2, a * 2), self.angle_deg)


# ─────────────────────────────────────────────────────────────────────────────
# Kalman filter for pupil tracking
# ─────────────────────────────────────────────────────────────────────────────

class PupilKalman:
    """
    4-state constant-velocity Kalman filter tracking [cx, cy, b, a].
    Handles blinks and brief occlusions gracefully; rejects outlier jumps.
    """

    _MEAS_NOISE  = 2.0    # measurement noise (pixels)
    _PROC_NOISE  = 0.5    # process noise
    _OUTLIER_SD  = 4.0    # reject measurements > N σ from prediction

    def __init__(self):
        # state: [cx, cy, b, a, vx, vy, vb, va]  (8D)
        self._kf   = cv2.KalmanFilter(8, 4)
        dt = 1.0
        F  = np.eye(8, dtype=np.float32)
        F[0, 4] = F[1, 5] = F[2, 6] = F[3, 7] = dt
        self._kf.transitionMatrix     = F
        self._kf.measurementMatrix    = np.zeros((4, 8), np.float32)
        self._kf.measurementMatrix[:4, :4] = np.eye(4, dtype=np.float32)
        q = self._PROC_NOISE
        self._kf.processNoiseCov      = np.eye(8, dtype=np.float32) * q
        r = self._MEAS_NOISE
        self._kf.measurementNoiseCov  = np.eye(4, dtype=np.float32) * r
        self._kf.errorCovPost         = np.eye(8, dtype=np.float32)
        self._initialised = False
        self._miss_streak = 0

    def update(self, result: PupilResult) -> PupilResult:
        if not result.detected:
            self._miss_streak += 1
            if self._initialised and self._miss_streak <= 5:
                pred = self._kf.predict()
                cx, cy, b, a = (float(pred[i, 0]) for i in range(4))
                return PupilResult(center=(cx, cy), axes=(b, a),
                                   angle_deg=result.angle_deg,
                                   diameter=(a + b),
                                   confidence=max(0.0, 0.3 - self._miss_streak * 0.05),
                                   detected=True)
            return result

        meas = np.array([[result.center[0]], [result.center[1]],
                         [result.axes[0]],   [result.axes[1]]],
                        dtype=np.float32)

        if not self._initialised:
            self._kf.statePre  = np.zeros((8, 1), np.float32)
            self._kf.statePost = np.zeros((8, 1), np.float32)
            self._kf.statePost[:4] = meas
            self._initialised = True
            self._miss_streak = 0
            return result

        pred = self._kf.predict()

        # Outlier rejection: if measurement is too far from prediction, skip KF
        diff = meas[:4] - pred[:4]
        innov_var = np.diag(self._kf.errorCovPre[:4, :4]).reshape(4, 1) + \
                    self._kf.measurementNoiseCov[:4, :4].diagonal().reshape(4, 1)
        mahal = float(np.max(np.abs(diff) / (np.sqrt(innov_var) + 1e-6)))
        if mahal > self._OUTLIER_SD:
            # re-initialise from this measurement
            self._kf.statePost[:4] = meas
            self._kf.statePost[4:] = 0
            self._miss_streak = 0
            return result

        corrected = self._kf.correct(meas)
        self._miss_streak = 0
        cx, cy, b, a = (float(corrected[i, 0]) for i in range(4))
        b, a = abs(b), abs(a)
        return PupilResult(center=(cx, cy), axes=(b, a),
                           angle_deg=result.angle_deg,
                           diameter=(a + b),
                           confidence=result.confidence,
                           detected=True)


# ─────────────────────────────────────────────────────────────────────────────
# Multi-stage geometric pupil detector
# ─────────────────────────────────────────────────────────────────────────────

class GeoDetector:
    """
    Fast, accurate geometric pupil detector tuned for near-IR eye cameras.

    Pipeline
    --------
    Stage 1 — Dark region candidate
        CLAHE → Gaussian blur → inpaint glints → percentile-adaptive threshold →
        morphology → contour scoring (circularity × solidity × darkness × prior)

    Stage 2 — Canny edge ellipse (gradient-weighted)
        Sobel gradient magnitude → strong edges near dark boundary →
        fitEllipseAMS on top-N gradient-weighted points

    Stage 3 — Starburst boundary refinement
        Cast 36 rays from coarse center → gradient maximum per ray →
        RANSAC inlier selection → refit → most accurate ellipse

    Stage 4 — Kalman filter tracking
        Constant-velocity Kalman; outlier rejection + blink coast
    """

    # ── tuning ────────────────────────────────────────────────────────────────
    CLAHE_CLIP       = 2.5
    CLAHE_TILE       = (8, 8)
    BLUR_K           = 5
    GLINT_THRESH     = 215          # pixels brighter than this are glints
    GLINT_DILATE     = 9            # grow glint mask before inpaint
    DARK_PERCENTILE  = 4.0          # anchor = this percentile of image
    DARK_HEADROOM    = 22           # threshold = anchor + headroom
    DARK_MAX_ABS     = 85           # clamp threshold to avoid over-thresholding
    MIN_AREA_FRAC    = 0.002
    MAX_AREA_FRAC    = 0.35
    MIN_CIRC         = 0.30
    MIN_SOLIDITY     = 0.80         # convex-hull solidity (rejects eyelashes)
    MIN_ASPECT       = 0.45
    CANNY_LOW        = 25
    CANNY_HIGH       = 90
    CANNY_DILATE     = 4
    EDGE_BAND_INNER  = 0.60         # keep edges inside [INNER×r, OUTER×r]
    EDGE_BAND_OUTER  = 1.40
    TOP_EDGE_FRAC    = 0.7          # keep top-N% edges by gradient strength
    MIN_EDGE_PTS     = 8
    STARBURST_RAYS   = 36
    STARBURST_STEPS  = 35           # samples per ray
    STARBURST_INNER  = 0.50
    STARBURST_OUTER  = 1.55
    STARBURST_GRAD_T = 12.0         # min gradient to accept a boundary point
    STARBURST_INLIER = 0.28         # RANSAC inlier tolerance (fraction of r)
    STARBURST_ACCEPT = 0.92         # only trust starburst-alone at very high confidence
    TEMPORAL_RADIUS  = 0.30

    # ROI padding: half-side = max(pupil_radius × ROI_PAD, ROI_MIN_HALF)
    ROI_PAD       = 3.4
    ROI_MIN_HALF  = 52   # pixels — never shrink ROI below this
    ROI_CONF_MIN  = 0.60 # only crop aggressively when prior is trustworthy

    def __init__(self, label: str = ""):
        self.label        = label
        self._clahe       = cv2.createCLAHE(self.CLAHE_CLIP, self.CLAHE_TILE)
        self._kalman      = PupilKalman()
        self._prev:       Optional[PupilResult] = None  # full-frame coords
        self._prev_local: Optional[PupilResult] = None  # ROI-local coords (current frame)

    # ── public API ────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> PupilResult:
        """
        Full pipeline on *frame*. Key speed optimisations:
          • Crops to a tight ROI around the last detection → 3-8× less pixels
          • Single Sobel pass cached and shared by Canny + Starburst stages
          • Skips Canny when Starburst confidence is already high (≥ 0.82)
        """
        gray = self._to_gray(frame)
        h, w = gray.shape

        # ── ROI crop ──────────────────────────────────────────────────────────
        x1, y1, x2, y2 = self._roi_bounds(w, h)
        roi      = gray[y1:y2, x1:x2]
        roi_area = (x2 - x1) * (y2 - y1)

        # Translate the previous full-frame detection into ROI-local coords so
        # _score_contour's temporal prior works in the correct coordinate space.
        if self._prev and self._prev.detected:
            self._prev_local = PupilResult(
                center=(self._prev.center[0] - x1, self._prev.center[1] - y1),
                axes=self._prev.axes,
                angle_deg=self._prev.angle_deg,
                diameter=self._prev.diameter,
                confidence=self._prev.confidence,
                detected=True,
            )
        else:
            self._prev_local = None

        # ── Stage 0: preprocess inside ROI ───────────────────────────────────
        enhanced   = self._preprocess(roi)
        glint_mask = self._glint_mask(enhanced)
        filled     = self._fill_glints(enhanced, glint_mask)

        dark_mask = self._dark_region(filled)
        candidate = self._best_contour(dark_mask, filled, roi_area)

        if candidate is None:
            return self._kalman.update(PupilResult())

        coarse = self._fit_ellipse_stage1(candidate)
        if coarse is None:
            return self._kalman.update(PupilResult())

        # Gradient on the glint-filled ROI is more stable than the raw ROI,
        # especially around hot reflections and eyelashes.
        grad = self._compute_gradient(filled)

        # ── Stage 3: vectorised starburst (fast path) ─────────────────────────
        star_result = self._starburst_refine(grad, coarse, roi_area)

        # ── Stage 2: gradient-weighted Canny refinement ───────────────────
        # Always run this stage. The previous "skip Canny if starburst looks good"
        # path was fast, but too willing to lock onto the wrong boundary.
        canny_result = self._refine_with_canny(roi, dark_mask, coarse,
                                               roi_area, grad)
        stage2 = canny_result if canny_result.detected else coarse
        # Re-run starburst on canny-refined center for best accuracy
        star2  = self._starburst_refine(grad, stage2, roi_area)
        if star2.detected and star2.confidence >= self.STARBURST_ACCEPT:
            best = star2
        else:
            best = stage2

        if not self._validate(best, roi_area):
            return self._kalman.update(PupilResult())

        # Shift ROI-local coordinates to full-frame coordinates
        full = PupilResult(
            center=(best.center[0] + x1, best.center[1] + y1),
            axes=best.axes,
            angle_deg=best.angle_deg,
            diameter=best.diameter,
            confidence=best.confidence,
            detected=True,
        )
        filtered = self._kalman.update(full)
        # Keep ROI centered on the filtered result so one bad fit does not
        # immediately drag the search window onto the wrong structure.
        self._prev = filtered if filtered.detected else full
        return filtered

    def _roi_bounds(self, w: int, h: int) -> Tuple[int, int, int, int]:
        """Return (x1,y1,x2,y2) tight around last detection, or full frame."""
        if (self._prev and self._prev.detected
                and self._prev.confidence >= self.ROI_CONF_MIN):
            cx, cy   = self._prev.center
            max_axis = max(self._prev.axes)
            half     = max(int(max_axis * self.ROI_PAD), self.ROI_MIN_HALF)
            x1 = max(0, int(cx) - half)
            y1 = max(0, int(cy) - half)
            x2 = min(w, int(cx) + half)
            y2 = min(h, int(cy) + half)
            if (x2 - x1) >= self.ROI_MIN_HALF and (y2 - y1) >= self.ROI_MIN_HALF:
                return x1, y1, x2, y2
        return 0, 0, w, h

    @staticmethod
    def _compute_gradient(gray: np.ndarray) -> np.ndarray:
        """Sobel gradient magnitude — computed once and shared across stages."""
        sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.magnitude(sx, sy)

    def draw_overlay(self, frame: np.ndarray, result: PupilResult,
                     debug: bool = False, fps: float = 0.0) -> np.ndarray:
        """Draw pupil ellipse + crosshair (+ optional debug stats) on *frame*."""
        out = frame.copy()
        h, w = out.shape[:2]

        # always show FPS in top-left corner
        fps_colour = (0, 220, 0) if fps >= 60 else (0, 180, 255) if fps >= 30 else (0, 60, 255)
        cv2.putText(out, f"{fps:.1f} fps", (4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, fps_colour, 1, cv2.LINE_AA)

        if not result.detected:
            return out

        cx, cy = int(result.center[0]), int(result.center[1])
        a1 = max(1, int(result.axes[0]))
        a2 = max(1, int(result.axes[1]))

        # confidence → colour: green (high) → red (low)
        conf   = result.confidence
        colour = (0, int(conf * 255), int((1 - conf) * 255))

        cv2.ellipse(out, (cx, cy), (a1, a2), result.angle_deg,
                    0, 360, colour, 2, cv2.LINE_AA)
        cv2.drawMarker(out, (cx, cy), (255, 255, 255),
                       cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
        cv2.circle(out, (cx, cy), 3, (0, 0, 255), -1, cv2.LINE_AA)

        if debug:
            lines = [
                f"d={result.diameter:.1f}px",
                f"conf={result.confidence:.2f}",
                f"cx={result.center[0]:.1f}  cy={result.center[1]:.1f}",
                f"axes={result.axes[0]:.1f}x{result.axes[1]:.1f}",
            ]
            y0 = h - 4 - 14 * (len(lines) - 1)
            for i, ln in enumerate(lines):
                cv2.putText(out, ln, (4, y0 + i * 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                            (200, 200, 200), 1, cv2.LINE_AA)
        return out

    # ── internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _to_gray(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame.copy()

    def _preprocess(self, gray: np.ndarray) -> np.ndarray:
        enhanced = self._clahe.apply(gray)
        return cv2.GaussianBlur(enhanced, (self.BLUR_K, self.BLUR_K), 0)

    def _glint_mask(self, img: np.ndarray) -> np.ndarray:
        _, mask = cv2.threshold(img, self.GLINT_THRESH, 255, cv2.THRESH_BINARY)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (self.GLINT_DILATE, self.GLINT_DILATE))
        return cv2.dilate(mask, k, iterations=1)

    @staticmethod
    def _fill_glints(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Inpaint glint regions (Telea algorithm).
        Working on a small ROI makes this fast (~0.3 ms on 80×80 px).
        Inpainting is essential: flat-fill leaves a hard intensity edge exactly
        where the pupil limbus is, causing Canny to detect the wrong boundary.
        """
        if not mask.any():
            return img
        return cv2.inpaint(img, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

    def _dark_region(self, img: np.ndarray) -> np.ndarray:
        """
        Dual-signal dark threshold:
          1. Otsu's method on the ROI — reliable bimodal pupil/iris split.
          2. Histogram percentile — provides a safety floor when Otsu overshoots.
        Uses the *lower* of the two to stay tight around the pupil.
        Clamps to DARK_MAX_ABS to prevent including bright iris tissue.
        """
        # Signal 1: Otsu (finds the optimal pupil-vs-background split)
        otsu_thresh, _ = cv2.threshold(img, 0, 255,
                                       cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Signal 2: histogram percentile (robust anchor near pupil dark peak)
        hist   = cv2.calcHist([img], [0], None, [256], [0, 256]).ravel()
        cumsum = np.cumsum(hist)
        anchor = float(np.searchsorted(cumsum,
                                       img.size * self.DARK_PERCENTILE / 100.0))
        pct_thresh = anchor + self.DARK_HEADROOM

        # Take the lower value; clamp to avoid over-including iris
        thresh = int(min(otsu_thresh, pct_thresh, self.DARK_MAX_ABS))

        _, mask = cv2.threshold(img, thresh, 255, cv2.THRESH_BINARY_INV)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
        return mask

    def _score_contour(self, cnt, img: np.ndarray, frame_area: int) -> float:
        area = cv2.contourArea(cnt)
        if area < frame_area * self.MIN_AREA_FRAC:
            return -1.0
        if area > frame_area * self.MAX_AREA_FRAC:
            return -1.0

        perim = cv2.arcLength(cnt, True)
        if perim < 1:
            return -1.0
        circ = 4 * math.pi * area / (perim * perim)
        if circ < self.MIN_CIRC:
            return -1.0

        # solidity: rejects crescent-shaped eyelash blobs
        hull   = cv2.convexHull(cnt)
        h_area = cv2.contourArea(hull)
        if h_area < 1:
            return -1.0
        solidity = area / h_area
        if solidity < self.MIN_SOLIDITY:
            return -1.0

        # darkness score (pupil is the darkest blob)
        tmp = np.zeros(img.shape, np.uint8)
        cv2.drawContours(tmp, [cnt], 0, 255, -1)
        mean_i     = float(cv2.mean(img, mask=tmp)[0])
        dark_score = 1.0 - mean_i / 255.0

        # temporal prior: reward proximity to previous detection
        # Uses _prev_local (ROI-local coords) — same space as the contour centroid.
        prior = 1.0
        ref = self._prev_local
        if ref and ref.detected:
            M = cv2.moments(cnt)
            if M["m00"]:
                cx = M["m10"] / M["m00"]
                cy = M["m01"] / M["m00"]
                dist  = math.hypot(cx - ref.center[0], cy - ref.center[1])
                max_d = math.hypot(*img.shape) * self.TEMPORAL_RADIUS
                prior = max(0.15, 1.0 - dist / max_d)

        return circ * 0.30 + solidity * 0.20 + dark_score * 0.35 + prior * 0.15

    def _best_contour(self, dark_mask: np.ndarray, img: np.ndarray,
                      frame_area: int) -> Optional[np.ndarray]:
        cnts, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return None
        # Pre-filter by area (cheap) before expensive per-contour scoring
        min_a = frame_area * self.MIN_AREA_FRAC
        max_a = frame_area * self.MAX_AREA_FRAC
        candidates = [c for c in cnts if min_a <= cv2.contourArea(c) <= max_a]
        if not candidates:
            return None
        # Only score top-8 by area so eyelash fields don't stall the loop
        candidates.sort(key=cv2.contourArea, reverse=True)
        candidates = candidates[:8]

        best_cnt   = None
        best_score = -1.0
        for cnt in candidates:
            s = self._score_contour(cnt, img, frame_area)
            if s > best_score:
                best_score = s
                best_cnt   = cnt
        return best_cnt if best_score > 0 else None

    def _fit_ellipse_stage1(self, cnt: np.ndarray) -> Optional[PupilResult]:
        if len(cnt) < 5:
            M = cv2.moments(cnt)
            if not M["m00"]:
                return None
            cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
            r      = math.sqrt(cv2.contourArea(cnt) / math.pi)
            return PupilResult(center=(cx, cy), axes=(r, r),
                               diameter=r * 2, confidence=0.3, detected=True)
        try:
            ellipse = cv2.fitEllipseAMS(cnt)
        except cv2.error:
            try:
                ellipse = cv2.fitEllipse(cnt)
            except cv2.error:
                return None
        return self._ellipse_to_result(ellipse, base_conf=0.55)

    def _refine_with_canny(self, gray: np.ndarray, dark_mask: np.ndarray,
                           coarse: PupilResult, frame_area: int,
                           grad: np.ndarray) -> PupilResult:
        """
        Gradient-weighted Canny refinement.
        Uses the pre-computed Sobel gradient (no redundant recompute).
        Keeps only the strongest edges near the coarse boundary.
        """
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.CANNY_DILATE * 2 + 1, self.CANNY_DILATE * 2 + 1))
        search_mask = cv2.dilate(dark_mask, k, iterations=2)

        edges = cv2.Canny(gray, self.CANNY_LOW, self.CANNY_HIGH)
        edges = cv2.bitwise_and(edges, edges, mask=search_mask)

        rows, cols = np.where(edges > 0)
        if len(rows) < self.MIN_EDGE_PTS:
            return coarse

        cx, cy = coarse.center
        a, b   = max(coarse.axes), min(coarse.axes)
        if a < 1 or b < 1:
            return coarse
        mean_r = (a + b) / 2

        xs = cols.astype(np.float32)
        ys = rows.astype(np.float32)
        dists = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
        band  = (dists > mean_r * self.EDGE_BAND_INNER) & \
                (dists < mean_r * self.EDGE_BAND_OUTER)
        xs, ys = xs[band], ys[band]

        if len(xs) < self.MIN_EDGE_PTS:
            return coarse

        # Use pre-computed gradient — no extra Sobel here
        strengths = grad[ys.astype(int), xs.astype(int)]
        cutoff    = np.percentile(strengths, (1 - self.TOP_EDGE_FRAC) * 100)
        keep      = strengths >= cutoff
        xs, ys    = xs[keep], ys[keep]

        if len(xs) < self.MIN_EDGE_PTS:
            return coarse

        pts_xy = np.stack([xs, ys], axis=1).reshape(-1, 1, 2)
        try:
            ellipse = cv2.fitEllipseAMS(pts_xy)
        except cv2.error:
            try:
                ellipse = cv2.fitEllipse(pts_xy)
            except cv2.error:
                return coarse

        result = self._ellipse_to_result(ellipse, base_conf=0.78, n_pts=len(xs))
        if not self._validate(result, frame_area):
            return coarse
        return result

    def _starburst_refine(self, gm: np.ndarray, coarse: PupilResult,
                          roi_area: int) -> PupilResult:
        """
        Fully vectorised starburst boundary sampling.
        Replaces 36×35 Python iterations with a single numpy gather operation:
          angles (N,) × t-samples (S,) → xs/ys (N×S) looked up in gradient image
          → argmax per row → boundary points → RANSAC via boolean mask → refit.
        """
        cx, cy = coarse.center
        a, b   = max(coarse.axes), min(coarse.axes)
        if a < 2 or b < 2:
            return coarse
        mean_r = (a + b) / 2

        h, w  = gm.shape
        N     = self.STARBURST_RAYS
        S     = self.STARBURST_STEPS
        angles = np.linspace(0.0, 2.0 * math.pi, N, endpoint=False)  # (N,)
        ts     = np.linspace(mean_r * self.STARBURST_INNER,
                             mean_r * self.STARBURST_OUTER, S)         # (S,)
        dx = np.cos(angles)   # (N,)
        dy = np.sin(angles)   # (N,)

        # Sample coordinates: (N, S)
        xs = cx + np.outer(dx, ts)
        ys = cy + np.outer(dy, ts)

        # Integer pixel coords, clamped
        xi = np.clip(np.round(xs).astype(np.int32), 0, w - 1)
        yi = np.clip(np.round(ys).astype(np.int32), 0, h - 1)

        # Mask samples that fell outside the image
        in_bounds = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)

        # Gather gradient values (N, S); zero out-of-bounds
        g_vals = gm[yi, xi]
        g_vals[~in_bounds] = 0.0

        # Best sample per ray
        best_s  = np.argmax(g_vals, axis=1)           # (N,)
        best_g  = g_vals[np.arange(N), best_s]        # (N,)
        accept  = best_g >= self.STARBURST_GRAD_T      # (N,)

        if accept.sum() < self.MIN_EDGE_PTS:
            return coarse

        # Sub-pixel boundary coordinates for accepted rays
        bx = (cx + dx * ts[best_s])[accept].astype(np.float32)  # (M,)
        by = (cy + dy * ts[best_s])[accept].astype(np.float32)  # (M,)
        pts_cv = np.stack([bx, by], axis=1).reshape(-1, 1, 2)

        try:
            ellipse = cv2.fitEllipseAMS(pts_cv)
        except cv2.error:
            try:
                ellipse = cv2.fitEllipse(pts_cv)
            except cv2.error:
                return coarse

        (ecx, ecy), (ew, eh), eang = ellipse
        ea, eb = max(ew, eh) / 2.0, min(ew, eh) / 2.0
        if ea < 1 or eb < 1:
            return coarse

        # Vectorised RANSAC inlier selection
        ang_rad = math.radians(eang)
        cos_a, sin_a = math.cos(ang_rad), math.sin(ang_rad)
        dx2 =  (bx - ecx) * cos_a + (by - ecy) * sin_a
        dy2 = -(bx - ecx) * sin_a + (by - ecy) * cos_a
        norm_dist = np.sqrt(np.maximum(0.0, (dx2 / ea) ** 2 + (dy2 / eb) ** 2))
        alg_dist  = np.abs(norm_dist - 1.0) * mean_r
        inliers   = alg_dist < mean_r * self.STARBURST_INLIER

        if inliers.sum() < self.MIN_EDGE_PTS:
            return coarse

        inlier_pts = np.stack([bx[inliers], by[inliers]], axis=1).reshape(-1, 1, 2)
        try:
            final_ell = cv2.fitEllipseAMS(inlier_pts)
        except cv2.error:
            try:
                final_ell = cv2.fitEllipse(inlier_pts)
            except cv2.error:
                return coarse

        coverage = float(inliers.sum()) / N
        result   = self._ellipse_to_result(final_ell, base_conf=0.92,
                                           n_pts=int(inliers.sum()),
                                           coverage=coverage)
        if not self._validate(result, roi_area):
            return coarse
        return result

    @staticmethod
    def _ellipse_to_result(ellipse, base_conf: float = 0.7,
                           n_pts: int = 20,
                           coverage: float = 1.0) -> PupilResult:
        (cx, cy), (w, h), angle = ellipse
        a = max(w, h) / 2
        b = min(w, h) / 2
        aspect = b / a if a > 0 else 0.0
        conf   = base_conf * aspect * min(1.0, n_pts / 50.0) * (0.5 + 0.5 * coverage)
        return PupilResult(
            center=(cx, cy),
            axes=(b, a),
            angle_deg=angle,
            diameter=(a + b),
            confidence=min(conf, 1.0),
            detected=True,
        )

    def _validate(self, result: PupilResult, frame_area: int) -> bool:
        if not result.detected:
            return False
        a, b = result.axes
        if a < 1 or b < 1:
            return False
        if (b / a if a > 0 else 0) < self.MIN_ASPECT:
            return False
        area = math.pi * a * b
        if area < frame_area * self.MIN_AREA_FRAC:
            return False
        if area > frame_area * self.MAX_AREA_FRAC:
            return False
        return True


# ─────────────────────────────────────────────────────────────────────────────
# Haar-cascade eye finder (for the scene RGB camera)
# ─────────────────────────────────────────────────────────────────────────────

class HaarEyeFinder:
    """
    Locates eye ROIs in a scene camera frame using Haar cascades:
    frontalface_default → eye detector within each face ROI.

    Then runs GeoDetector inside each eye ROI, so detection quality
    is high even without a dedicated IR camera.
    """

    def __init__(self):
        base = cv2.data.haarcascades
        self._face_cc = cv2.CascadeClassifier(
            base + "haarcascade_frontalface_default.xml")
        self._eye_cc  = cv2.CascadeClassifier(
            base + "haarcascade_eye.xml")
        self._eye_gl_cc = cv2.CascadeClassifier(
            base + "haarcascade_eye_tree_eyeglasses.xml")
        self._geo     = GeoDetector(label="scene")

    def detect(self, frame: np.ndarray):
        """
        Returns list of dicts:
          { "face_box": (x,y,w,h), "eye_box": (x,y,w,h),
            "pupil": PupilResult,  "eye_roi": np.ndarray }
        """
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray  = cv2.equalizeHist(gray)

        faces = self._face_cc.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(60, 60), flags=cv2.CASCADE_SCALE_IMAGE)

        results = []
        if not len(faces):
            return results

        for (fx, fy, fw, fh) in faces:
            # upper half of face contains eyes
            eye_zone_gray = gray[fy: fy + fh // 2, fx: fx + fw]
            eye_zone_bgr  = frame[fy: fy + fh // 2, fx: fx + fw]

            eyes = self._eye_cc.detectMultiScale(
                eye_zone_gray, scaleFactor=1.1, minNeighbors=6,
                minSize=(20, 20))
            if not len(eyes):
                eyes = self._eye_gl_cc.detectMultiScale(
                    eye_zone_gray, scaleFactor=1.1, minNeighbors=4,
                    minSize=(20, 20))

            for (ex, ey, ew, eh) in eyes[:2]:   # at most 2 eyes
                eye_roi   = eye_zone_bgr[ey: ey + eh, ex: ex + ew]
                pupil     = self._geo.detect(eye_roi)
                # shift pupil coordinates into full-frame space
                if pupil.detected:
                    px = pupil.center[0] + fx + ex
                    py = pupil.center[1] + fy + ey
                    pupil = PupilResult(
                        center=(px, py),
                        axes=pupil.axes,
                        angle_deg=pupil.angle_deg,
                        diameter=pupil.diameter,
                        confidence=pupil.confidence,
                        detected=True,
                    )
                results.append({
                    "face_box": (fx, fy, fw, fh),
                    "eye_box":  (fx + ex, fy + ey, ew, eh),
                    "pupil":    pupil,
                    "eye_roi":  eye_roi,
                })
        return results

    def draw_overlay(self, frame: np.ndarray, detections: list,
                     debug: bool = False, fps: float = 0.0) -> np.ndarray:
        out = frame.copy()

        # FPS stamp top-left
        fps_colour = (0, 220, 0) if fps >= 25 else (0, 180, 255) if fps >= 15 else (0, 60, 255)
        cv2.putText(out, f"{fps:.1f} fps", (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, fps_colour, 1, cv2.LINE_AA)

        drawn_faces: set = set()
        for d in detections:
            fx, fy, fw, fh = d["face_box"]
            if (fx, fy) not in drawn_faces:
                cv2.rectangle(out, (fx, fy), (fx + fw, fy + fh),
                              (200, 200, 0), 1, cv2.LINE_AA)
                drawn_faces.add((fx, fy))
            ex, ey, ew, eh = d["eye_box"]
            cv2.rectangle(out, (ex, ey), (ex + ew, ey + eh),
                          (0, 180, 255), 1, cv2.LINE_AA)
            p = d["pupil"]
            if p.detected:
                cx, cy = int(p.center[0]), int(p.center[1])
                a1, a2 = max(1, int(p.axes[0])), max(1, int(p.axes[1]))
                conf   = p.confidence
                colour = (0, int(conf * 255), int((1 - conf) * 255))
                cv2.ellipse(out, (cx, cy), (a1, a2), p.angle_deg,
                            0, 360, colour, 1, cv2.LINE_AA)
                cv2.drawMarker(out, (cx, cy), (255, 255, 255),
                               cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)
                if debug:
                    cv2.putText(out, f"d={p.diameter:.1f}", (cx + 8, cy - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                (200, 200, 200), 1, cv2.LINE_AA)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Swirski & Dodgson 2013 + Dierkes 2019 — 3D gaze direction model
# (same maths as gaze_mapper_rerun.py, wired to GeoDetector ellipse output)
# ─────────────────────────────────────────────────────────────────────────────

# Pupil Cam2 192×192 default intrinsics  (f ≈ 1 mm / 3 µm pixel = 333 px)
_EYE_K = np.array([[333., 0., 96.],
                    [0., 333., 96.],
                    [0.,   0.,  1.]], dtype=np.float64)

# Physical eye constants (Dierkes 2019 / Swirski 2013)
_R_EYE   = 12.0   # eyeball radius mm
_R_COR   = 7.8    # corneal radius mm
_COR_OFF = 5.0    # corneal apex offset from eye centre mm
_N_AIR   = 1.000277
_N_COR   = 1.376


class _Swirski3D:
    """
    Fits a 3D eyeball sphere centre to a rolling window of 2D pupil ellipses
    (Swirski & Dodgson 2013, ETRA).  IRLS least-squares ray bundle.
    """
    WINDOW  = 200
    MIN_OBS = 40

    def __init__(self, K: np.ndarray = _EYE_K):
        self.K      = K.astype(np.float64)
        self.K_inv  = np.linalg.inv(self.K)
        self._rays: collections.deque = collections.deque(maxlen=self.WINDOW)
        self.centre: Optional[np.ndarray] = None
        self._n = 0

    def update(self, ellipse) -> Optional[np.ndarray]:
        ray = self._lift(ellipse)
        if ray is None:
            return self.centre
        self._rays.append(ray)
        self._n += 1
        if self._n >= self.MIN_OBS:
            self.centre = self._irls()
        return self.centre

    def gaze_direction(self, ellipse) -> Optional[np.ndarray]:
        if self.centre is None:
            return None
        ray = self._lift(ellipse)
        if ray is None:
            return None
        o, d = ray
        t  = np.dot(self.centre - o, d)
        p3 = o + t * d
        v  = p3 - self.centre
        n  = np.linalg.norm(v)
        return v / n if n > 1e-9 else None

    def _lift(self, ellipse):
        (cx, cy), (ew, eh), ang = ellipse
        a, b = max(ew, eh) / 2., min(ew, eh) / 2.
        if a < 1e-6:
            return None
        cos_a, sin_a = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        R2 = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        M2 = R2 @ np.diag([1 / (a*a), 1 / (b*b)]) @ R2.T
        E  = np.array([
            [M2[0,0], M2[0,1], -(M2[0,0]*cx + M2[0,1]*cy)],
            [M2[1,0], M2[1,1], -(M2[1,0]*cx + M2[1,1]*cy)],
            [-(M2[0,0]*cx + M2[0,1]*cy),
             -(M2[1,0]*cx + M2[1,1]*cy),
              M2[0,0]*cx*cx + 2*M2[0,1]*cx*cy + M2[1,1]*cy*cy - 1.0]])
        try:
            E_inv = np.linalg.inv(E)
        except np.linalg.LinAlgError:
            return None
        C_star = self.K_inv.T @ E_inv @ self.K_inv
        _, vecs = np.linalg.eigh(C_star)
        n_cand = vecs[:, 2]
        p_hom  = self.K_inv @ np.array([cx, cy, 1.])
        p_hom /= np.linalg.norm(p_hom)
        if np.dot(n_cand, p_hom) < 0:
            n_cand = -n_cand
        if n_cand[2] < 0:
            n_cand = -n_cand
        return (np.zeros(3), p_hom / np.linalg.norm(p_hom))

    def _irls(self) -> np.ndarray:
        rays = list(self._rays)
        w    = np.ones(len(rays))
        p    = np.zeros(3)
        for _ in range(8):
            A = np.zeros((3, 3))
            b = np.zeros(3)
            for i, (o, d) in enumerate(rays):
                P  = np.eye(3) - np.outer(d, d)
                A += w[i] * P
                b += w[i] * (P @ o)
            try:
                p = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                break
            res = np.array([np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (p - o))
                            for o, d in rays])
            med = np.median(res) + 1e-9
            w   = np.where(res < 3*med, 1.0 / (res / med + 1e-3), 1e-6)
        return p


class _Dierkes2019:
    """
    Refraction-corrected gaze ray from a single pupil ellipse.
    Returns (ray_origin, ray_direction) in mm camera frame.
    (Dierkes, Kassner & Bulling, ETRA 2019)
    """

    def __init__(self, K: np.ndarray, sw: _Swirski3D):
        self.K     = K.astype(np.float64)
        self.K_inv = np.linalg.inv(K)
        self.sw    = sw

    def gaze_ray(self, ellipse
                 ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        C = self.sw.centre
        if C is None:
            return None
        (cx, cy), _, _ = ellipse
        d = self.K_inv @ np.array([cx, cy, 1.])
        d /= np.linalg.norm(d)
        # sphere-ray intersection
        b2 = -2 * np.dot(d, C)
        cc = np.dot(C, C) - _R_EYE**2
        disc = b2*b2 - 4*cc
        t = (-b2 - math.sqrt(max(disc, 0))) / 2 if disc >= 0 else np.dot(d, C)
        if t <= 0:
            return None
        p_obs = d * t
        gaze_approx = p_obs - C
        g_n = np.linalg.norm(gaze_approx)
        if g_n < 1e-9:
            return None
        gaze_approx /= g_n
        C_apex  = C + _COR_OFF * gaze_approx
        k       = (_N_COR / _N_AIR) - 1.0
        v       = p_obs - C_apex
        n_hat   = C_apex - C
        nn      = np.linalg.norm(n_hat)
        if nn < 1e-9:
            return None
        n_hat  /= nn
        delta   = k * np.dot(v, n_hat) * n_hat
        p_cor   = p_obs - delta
        ray_dir = p_cor - C
        rdn     = np.linalg.norm(ray_dir)
        return (p_cor, ray_dir / rdn) if rdn > 1e-9 else None


class GazeModel3D:
    """
    Per-eye 3D model wrapper.  Call update() each frame to feed a new ellipse;
    read .gaze_phi_theta for (azimuth, elevation) in radians, or
    .gaze_direction for the 3-vector, both in eye-camera space.

    When both eyes are available, binocular_direction() averages them.
    """

    def __init__(self, K: np.ndarray = _EYE_K):
        self.sw = _Swirski3D(K)
        self.dk = _Dierkes2019(K, self.sw)
        self.gaze_direction: Optional[np.ndarray] = None
        self.gaze_phi_theta: Optional[Tuple[float, float]] = None

    def update(self, ellipse) -> bool:
        self.sw.update(ellipse)
        ray = self.dk.gaze_ray(ellipse)
        if ray is None:
            return False
        d = ray[1]
        self.gaze_direction = d
        self.gaze_phi_theta = (
            math.atan2(d[0], d[2]),   # phi   (azimuth)
            math.atan2(-d[1], math.sqrt(d[0]**2 + d[2]**2)),  # theta (elevation)
        )
        return True

    @staticmethod
    def binocular_direction(d_l: Optional[np.ndarray],
                             d_r: Optional[np.ndarray]
                             ) -> Optional[np.ndarray]:
        parts = [d for d in (d_l, d_r) if d is not None]
        if not parts:
            return None
        m = np.mean(parts, axis=0)
        n = np.linalg.norm(m)
        return m / n if n > 1e-9 else None


# ─────────────────────────────────────────────────────────────────────────────
# Gaze calibration + mapping
# ─────────────────────────────────────────────────────────────────────────────

CAL_PATH = os.path.join(os.path.dirname(__file__), "geo_gaze_cal.pkl")

# Bright green dot — easy to find in scene camera via HSV
_DOT_COLOR_BGR   = (0, 255, 80)    # OpenCV BGR
_DOT_COLOR_SDL   = (0, 255, 80)    # pygame RGB  (same)
_DOT_HSV_LO      = np.array([35,  140, 140], dtype=np.uint8)
_DOT_HSV_HI      = np.array([90,  255, 255], dtype=np.uint8)


@dataclass
class _CalDot:
    screen_xy:    Tuple[int, int]
    # Per-eye samples — Pupil Labs keeps eyes separate for binocular model
    left_samples:  List[np.ndarray] = field(default_factory=list)   # (2,) left  norm_pos
    right_samples: List[np.ndarray] = field(default_factory=list)   # (2,) right norm_pos
    scene_samples: List[np.ndarray] = field(default_factory=list)   # (2,) scene_norm [0,1]²
    feat_3d_samp:  List[np.ndarray] = field(default_factory=list)   # (2,) (phi,theta)
    # Computed robust means
    left_mean:  Optional[np.ndarray] = None
    right_mean: Optional[np.ndarray] = None
    scene_norm: Optional[np.ndarray] = None   # from ArUco homography or blob
    loo_err:    float = 0.0

    @property
    def pupil_mean(self) -> Optional[np.ndarray]:
        """Binocular mean of left + right (for backward compat)."""
        pts = [m for m in (self.left_mean, self.right_mean) if m is not None]
        return np.mean(pts, axis=0) if pts else None

    @pupil_mean.setter
    def pupil_mean(self, v: Optional[np.ndarray]):
        """Legacy setter used by older code paths — ignored here."""
        pass


class GazeCalibration:
    """
    Pupil-Labs-style 2D gaze calibration.

    Matches Pupil Labs gazer_2d.py exactly:
    ────────────────────────────────────────
    • Polynomial features per eye: [x, y, x·y, x², y², (x·y)²]  (6 features)
    • Binocular model: left_feats ++ right_feats → 12 features
    • Model:  sklearn LinearRegression  (same as Pupil Labs)
    • Targets: SCENE CAMERA normalised coordinates [0,1]²
      – if ArUco markers are detected in the scene camera, the screen
        corners establish an H_screen→scene homography which projects
        each calibration dot to its exact scene position.
      – otherwise falls back to blob detection then proportional.

    Architecture (mirrors Pupil Capture's 2D + 3D modes):
    ───────────────────────────────────────────────────────
    • Shows a 4×4 grid of dots on a fullscreen pygame window.
    • Draws 4 ArUco (DICT_4X4_50) markers at screen corners so the
      scene camera can locate the screen automatically.

    • For each dot the calibration simultaneously records:
        – binocular pupil norm_pos  (px/W, py/H)  from GeoDetector
        – (optional) 3D gaze direction (phi, theta) from Swirski+Dierkes
        – where the green dot appears in the scene camera via HSV blob detection
          (falls back to proportional projection if blob not found)

    • After collection two mappers are fitted:

        SCENE mapper  (primary — like Pupil Labs' 2D gaze mapper):
            pupil_norm  →  scene_norm  (normalised scene-camera coordinates)
            Polynomial degree-2/3 + RidgeCV.  At runtime:
                (su, sv) ∈ [0,1]²  →  (su*W_scene, sv*H_scene) px on scene frame

        SCREEN mapper (fallback — for when no scene camera):
            pupil_norm  →  screen_norm  ∈ [0,1]²

        SCENE-3D mapper (optional, --3d flag):
            (phi, theta) gaze angles  →  scene_norm
            More accurate because gaze angles are geometrically
            meaningful and account for head slippage.

    LOO cross-validation error is reported in scene-camera pixels.
    Calibration is saved to geo_gaze_cal.pkl.
    """

    GRID        = 5          # 5×5 for maximum calibration accuracy
    MARGIN      = 0.08
    SAMPLES     = 70        # more samples per dot for tighter fit
    SETTLE_MS   = 350       # longer settle to avoid saccade contamination

    def __init__(self):
        # ── Pupil Labs-style binocular model ──────────────────────────────
        # Input:  [left_x, left_y, right_x, right_y]
        # Features: PL polynomial on each eye, stacked → 12 features
        # Output: [scene_u, scene_v]  normalised in [0,1]²
        self._bino_reg: Optional["LinearRegression"] = None   # binocular
        self._left_reg: Optional["LinearRegression"] = None   # monocular L
        self._right_reg: Optional["LinearRegression"] = None  # monocular R

        # Screen→scene homography (3×3, from ArUco corner detection)
        # Maps screen pixel → scene normalised coords
        self.H_screen_to_scene: Optional[np.ndarray] = None

        # ArUco corner positions on screen (set during run())
        self._aruco_screen_pts: Optional[np.ndarray] = None  # (4,2) screen px
        self._aruco_msize: int = 0

        self.screen_w   = 0
        self.screen_h   = 0
        self.scene_w    = 0   # set if scene camera is present
        self.scene_h    = 0
        self.is_fitted  = False
        self.has_homo   = False   # True when ArUco H is available
        self.loo_px     = float("inf")
        self.dots: List[_CalDot] = []

    # ── calibration UI ───────────────────────────────────────────────────────

    def run(self, get_pupils_raw,
            get_norm_pos=None,      # kept for compatibility, unused
            get_scene_frame=None,
            get_gaze3d=None,
            expect_left: bool = True,
            expect_right: bool = True,
            save_path: str = CAL_PATH) -> bool:
        """
        Fullscreen pygame calibration window.

        Parameters
        ----------
        get_pupils_raw   : () → (left: Optional[PupilResult], right: Optional[PupilResult])
                           Returns per-eye results for separate binocular fitting.
        get_scene_frame  : () → Optional[np.ndarray BGR]   scene camera frame
        get_gaze3d       : () → Optional[np.ndarray(2,)]   (phi, theta) gaze angles

        Fixation-based triggering (no SPACE key required):
          • Fixation ring fills as gaze holds steady on dot for ~0.5 s
          • Collection starts automatically — no keyboard needed
          • SPACE still forces immediate collection if keyboard focus works

        If ArUco (DICT_4X4_50) markers are visible at the screen corners in
        the scene camera, the screen-to-scene homography is computed and every
        calibration dot is mapped to exact scene coordinates automatically.

        Returns True on success.
        """
        if not PYGAME_AVAILABLE:
            print("ERROR: pygame not installed.  pip install pygame")
            return False

        pygame.init()

        # macOS: bring pygame window to front so it receives keyboard events
        try:
            import subprocess as _sp
            _sp.Popen(
                ["osascript", "-e",
                 'tell application "System Events" to set frontmost of '
                 'every process whose unix id is ' + str(os.getpid()) +
                 ' to true'],
                stdout=_sp.DEVNULL, stderr=_sp.DEVNULL,
            )
        except Exception:
            pass

        info = pygame.display.Info()
        W = info.current_w or 1920
        H = info.current_h or 1080
        surf  = pygame.display.set_mode((W, H), pygame.FULLSCREEN)
        pygame.display.set_caption("Gaze Calibration")
        pygame.event.set_allowed([pygame.QUIT, pygame.KEYDOWN, pygame.KEYUP])
        clock = pygame.time.Clock()
        try:
            font   = pygame.font.SysFont("helveticaneue", 18)
            font_s = pygame.font.SysFont("helveticaneue", 14)
        except Exception:
            font   = pygame.font.Font(None, 22)
            font_s = pygame.font.Font(None, 18)
        self.screen_w, self.screen_h = W, H

        # ── ArUco markers at 4 screen corners (for scene-camera detection) ──
        # Make them physically large and surround them with a white margin;
        # without this, LCD-on-dark-background detection is unreliable.
        MSIZE = int(min(W, H) * 0.12)   # marker side in pixels
        MPAD  = int(min(W, H) * 0.02)   # padding from edge
        MBOX  = MSIZE + int(MSIZE * 0.35)  # white box size around marker
        MINNER = (MBOX - MSIZE) // 2
        # screen pixel positions of each marker's top-left corner, IDs 0-3
        _aruco_tl = [
            (MPAD,         MPAD),           # ID 0: top-left
            (W-MPAD-MBOX, MPAD),            # ID 1: top-right
            (MPAD,         H-MPAD-MBOX),    # ID 2: bottom-left
            (W-MPAD-MBOX, H-MPAD-MBOX),     # ID 3: bottom-right
        ]
        self._aruco_msize = MSIZE
        # 4 corner points of the full screen in screen pixel space
        # (used as src for H computation)
        self._aruco_screen_pts = np.array(
            [[0, 0], [W, 0], [0, H], [W, H]], dtype=np.float32)

        # Pre-render ArUco marker surfaces
        _aruco_surfs = []
        if ARUCO_AVAILABLE:
            for mid in range(4):
                img = np.zeros((MSIZE, MSIZE), dtype=np.uint8)
                cv2.aruco.generateImageMarker(_ARUCO_DICT, mid, MSIZE, img)
                boxed = np.full((MBOX, MBOX), 255, dtype=np.uint8)
                boxed[MINNER:MINNER+MSIZE, MINNER:MINNER+MSIZE] = img
                rgb = cv2.cvtColor(boxed, cv2.COLOR_GRAY2RGB)
                _aruco_surfs.append(
                    pygame.surfarray.make_surface(rgb.swapaxes(0, 1)))

        n  = self.GRID
        mx, my = int(W * self.MARGIN), int(H * self.MARGIN)
        pts = [(int(mx + i * (W - 2*mx) / (n-1)),
                int(my + j * (H - 2*my) / (n-1)))
               for j in range(n) for i in range(n)]
        rng = np.random.default_rng(42)
        pts = [pts[i] for i in rng.permutation(len(pts))]
        self.dots = [_CalDot(screen_xy=p) for p in pts]

        BG   = (10, 10, 10)
        DONE = (50, 50, 50)
        ACT  = _DOT_COLOR_SDL          # bright green — must match HSV detector
        WHT  = (240, 240, 240)
        GREY = (120, 120, 120)
        CYAN = (0, 200, 255)
        WARN = (255, 180, 40)

        # ── Fixation-detection constants (Pupil Labs style) ──────────────
        FIX_WIN    = 28           # longer stability window
        FIX_THRESH = 0.020        # tighter fixation spread threshold
        FIX_NEEDED = 24           # require more stable frames before lock
        LOCK_HOLD_S = 0.40        # once locked, hold before collecting
        MAX_COLLECT_S = 4.0       # bail out if one eye never stabilizes
        MIN_EYE_FRAC = 0.70       # minimum fraction of SAMPLES per expected eye
        SPACE_FORCE = False

        # ── ArUco homography state ────────────────────────────────────────
        _H_s2s: Optional[np.ndarray] = None      # screen_px → scene_norm H
        _aruco_frame_count = 0

        def _try_build_aruco_H():
            """Try to detect ArUco markers in scene frame → H_screen_to_scene."""
            nonlocal _H_s2s
            if not ARUCO_AVAILABLE or get_scene_frame is None:
                return
            sf = get_scene_frame()
            if sf is None:
                return
            fh, fw = sf.shape[:2]
            gray = cv2.cvtColor(sf, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = _aruco_detect(gray)
            if ids is None or len(ids) < 4:
                return
            # Build screen_px ↔ scene_px correspondences from marker corners
            src, dst = [], []
            # Expected screen corners for each marker ID (in screen pixels):
            # ID0=TL, ID1=TR, ID2=BL, ID3=BR — we use all 4 corners of each
            _screen_corners_of = {
                0: [(MPAD + MINNER,         MPAD + MINNER),
                    (MPAD + MINNER + MSIZE, MPAD + MINNER),
                    (MPAD + MINNER,         MPAD + MINNER + MSIZE),
                    (MPAD + MINNER + MSIZE, MPAD + MINNER + MSIZE)],
                1: [(W-MPAD-MBOX + MINNER,         MPAD + MINNER),
                    (W-MPAD-MBOX + MINNER + MSIZE, MPAD + MINNER),
                    (W-MPAD-MBOX + MINNER,         MPAD + MINNER + MSIZE),
                    (W-MPAD-MBOX + MINNER + MSIZE, MPAD + MINNER + MSIZE)],
                2: [(MPAD + MINNER,         H-MPAD-MBOX + MINNER),
                    (MPAD + MINNER + MSIZE, H-MPAD-MBOX + MINNER),
                    (MPAD + MINNER,         H-MPAD-MBOX + MINNER + MSIZE),
                    (MPAD + MINNER + MSIZE, H-MPAD-MBOX + MINNER + MSIZE)],
                3: [(W-MPAD-MBOX + MINNER,         H-MPAD-MBOX + MINNER),
                    (W-MPAD-MBOX + MINNER + MSIZE, H-MPAD-MBOX + MINNER),
                    (W-MPAD-MBOX + MINNER,         H-MPAD-MBOX + MINNER + MSIZE),
                    (W-MPAD-MBOX + MINNER + MSIZE, H-MPAD-MBOX + MINNER + MSIZE)],
            }
            ids_flat = ids.flatten()
            for ci, mid in enumerate(ids_flat):
                if mid not in _screen_corners_of:
                    continue
                sc = _screen_corners_of[mid]
                dc = corners[ci][0]  # (4,2) scene pixel
                src.extend(sc)
                dst.extend(dc.tolist())
            if len(src) < 8:
                return
            src_a = np.array(src, dtype=np.float32)
            dst_a = np.array(dst, dtype=np.float32) / np.array([fw, fh],
                                                                dtype=np.float32)
            H_s2s, hmask = cv2.findHomography(src_a, dst_a, cv2.RANSAC, 3.0)
            if H_s2s is not None and hmask is not None and hmask.sum() >= 6:
                _H_s2s = H_s2s
                self.H_screen_to_scene = H_s2s
                self.has_homo = True

        idx   = 0
        state = "wait"
        t_collect_start = 0.0
        t_lock_start: Optional[float] = None
        stab_q: collections.deque = collections.deque(maxlen=FIX_WIN)
        blob_hits = 0
        blob_tries = 0

        pygame.event.clear()
        pygame.display.flip()

        def _fix_status(q):
            """Returns (stable_frames, fraction_0_to_1)."""
            if len(q) < 3:
                return 0, 0.0
            arr = np.asarray(list(q), dtype=np.float64)
            sprd = float(max(np.ptp(arr[:, 0]), np.ptp(arr[:, 1])))
            if sprd >= FIX_THRESH:
                return 0, 0.0
            n    = sum(1 for i in range(1, len(arr))
                       if math.hypot(arr[i,0]-arr[i-1,0],
                                     arr[i,1]-arr[i-1,1]) < FIX_THRESH)
            frac = min(1.0, n / FIX_NEEDED)
            return n, frac

        while idx < len(self.dots):
            clock.tick(60)
            pygame.event.pump()

            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    pygame.quit(); return False
                if ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        pygame.quit(); return False
                    if ev.key == pygame.K_SPACE and state == "wait":
                        SPACE_FORCE = True
                        stab_q.clear()
                    if ev.key == pygame.K_r and state == "wait" and idx > 0:
                        idx -= 1
                        self.dots[idx].left_samples.clear()
                        self.dots[idx].right_samples.clear()
                        self.dots[idx].scene_samples.clear()
                        self.dots[idx].feat_3d_samp.clear()
                        self.dots[idx].left_mean = None
                        self.dots[idx].right_mean = None
                        self.dots[idx].scene_norm = None
                        stab_q.clear()

            now = time.monotonic()

            # ── ArUco detection (every 15 frames during wait) ─────────────
            _aruco_frame_count += 1
            if state == "wait" and _aruco_frame_count % 5 == 0:
                _try_build_aruco_H()

            # ── get current per-eye pupil positions ───────────────────────
            pr = get_pupils_raw()
            res_l = pr[0] if pr is not None else None
            res_r = pr[1] if pr is not None else None
            # binocular mean for fixation stability detection
            bino_pos = None
            pts_bino = []
            for r, fw_e, fh_e in ((res_l, 192, 192), (res_r, 192, 192)):
                if r is not None and r.detected and r.confidence >= 0.35:
                    pts_bino.append(np.array([r.center[0] / max(fw_e, 1),
                                               r.center[1] / max(fh_e, 1)]))
            if pts_bino:
                bino_pos = np.mean(pts_bino, axis=0)

            # ── feed stability queue ──────────────────────────────────────
            if state == "wait":
                if bino_pos is not None:
                    stab_q.append(bino_pos)

                stab_n, stab_frac = _fix_status(stab_q)

                scene_ready = (get_scene_frame is None) or (_H_s2s is not None)
                if SPACE_FORCE:
                    state           = "collecting"
                    t_collect_start = now
                    t_lock_start    = None
                    SPACE_FORCE     = False
                    stab_q.clear()
                    self.dots[idx].left_samples.clear()
                    self.dots[idx].right_samples.clear()
                    self.dots[idx].scene_samples.clear()
                    self.dots[idx].feat_3d_samp.clear()
                elif stab_n >= FIX_NEEDED and scene_ready:
                    if t_lock_start is None:
                        t_lock_start = now
                    elif (now - t_lock_start) >= LOCK_HOLD_S:
                        state           = "collecting"
                        t_collect_start = now
                        t_lock_start    = None
                        stab_q.clear()
                        self.dots[idx].left_samples.clear()
                        self.dots[idx].right_samples.clear()
                        self.dots[idx].scene_samples.clear()
                        self.dots[idx].feat_3d_samp.clear()
                else:
                    t_lock_start = None

            # ── collect samples ───────────────────────────────────────────
            elif state == "collecting":
                elapsed_ms = (now - t_collect_start) * 1000
                if elapsed_ms > self.SETTLE_MS:
                    # per-eye pupil positions (Pupil Labs binocular model needs both)
                    frame_w_l = getattr(res_l, '_fw', 192) if res_l else 192
                    frame_h_l = getattr(res_l, '_fh', 192) if res_l else 192
                    frame_w_r = getattr(res_r, '_fw', 192) if res_r else 192
                    frame_h_r = getattr(res_r, '_fh', 192) if res_r else 192
                    if res_l is not None and res_l.detected and res_l.confidence >= 0.35:
                        self.dots[idx].left_samples.append(
                            np.array([res_l.center[0] / max(frame_w_l, 1),
                                      res_l.center[1] / max(frame_h_l, 1)],
                                     dtype=np.float64))
                    if res_r is not None and res_r.detected and res_r.confidence >= 0.35:
                        self.dots[idx].right_samples.append(
                            np.array([res_r.center[0] / max(frame_w_r, 1),
                                      res_r.center[1] / max(frame_h_r, 1)],
                                     dtype=np.float64))

                    # scene blob detection (only if ArUco H not available)
                    if _H_s2s is None and get_scene_frame is not None:
                        sf = get_scene_frame()
                        if sf is not None:
                            blob_tries += 1
                            sn = self._find_blob_in_scene(sf)
                            if sn is not None:
                                blob_hits += 1
                                self.dots[idx].scene_samples.append(
                                    np.asarray(sn, dtype=np.float64))

                    if get_gaze3d is not None:
                        g3 = get_gaze3d()
                        if g3 is not None:
                            self.dots[idx].feat_3d_samp.append(
                                np.asarray(g3, dtype=np.float64))

                n_l = len(self.dots[idx].left_samples)
                n_r = len(self.dots[idx].right_samples)
                n_samp = max(n_l, n_r)
                min_eye_samples = max(1, int(self.SAMPLES * MIN_EYE_FRAC))
                left_ok  = (not expect_left)  or (n_l >= min_eye_samples)
                right_ok = (not expect_right) or (n_r >= min_eye_samples)
                timed_out = (now - t_collect_start) >= MAX_COLLECT_S
                if n_samp >= self.SAMPLES and left_ok and right_ok:
                    if self.dots[idx].left_samples:
                        self.dots[idx].left_mean = self._robust_mean(
                            self.dots[idx].left_samples)
                    if self.dots[idx].right_samples:
                        self.dots[idx].right_mean = self._robust_mean(
                            self.dots[idx].right_samples)
                    # Scene norm from ArUco H (best) or blob (fallback)
                    if _H_s2s is not None:
                        # Project calibration dot position through H
                        px, py = self.dots[idx].screen_xy
                        pt = np.array([[[float(px), float(py)]]], dtype=np.float32)
                        dst = cv2.perspectiveTransform(pt, _H_s2s)
                        sn = (float(np.clip(dst[0,0,0], 0.0, 1.0)),
                              float(np.clip(dst[0,0,1], 0.0, 1.0)))
                        self.dots[idx].scene_norm = np.array(sn)
                    elif self.dots[idx].scene_samples:
                        self.dots[idx].scene_norm = self._robust_mean(
                            self.dots[idx].scene_samples)
                    state = "wait"
                    idx  += 1
                    stab_q.clear()
                elif timed_out and not (left_ok and right_ok):
                    # Don't advance on weak data; force the user to reacquire
                    # the current point for a cleaner sample set.
                    self.dots[idx].left_samples.clear()
                    self.dots[idx].right_samples.clear()
                    self.dots[idx].scene_samples.clear()
                    self.dots[idx].feat_3d_samp.clear()
                    state = "wait"
                    stab_q.clear()
                    t_lock_start = None

            min_eye_samples = max(1, int(self.SAMPLES * MIN_EYE_FRAC))

            # ── draw ──────────────────────────────────────────────────────
            surf.fill(BG)

            # ArUco markers at corners
            if _aruco_surfs:
                for mid, (tx, ty) in enumerate(_aruco_tl):
                    surf.blit(_aruco_surfs[mid], (tx, ty))

            # calibration dots
            for i, dot in enumerate(self.dots):
                if i < idx:
                    col = (50, 210, 90) if dot.loo_err < 40 else WARN
                    pygame.draw.circle(surf, col, dot.screen_xy, 7, 2)
                elif i == idx:
                    pygame.draw.circle(surf, ACT,  dot.screen_xy, 14)
                    pygame.draw.circle(surf, WHT,  dot.screen_xy,  4)
                else:
                    pygame.draw.circle(surf, DONE, dot.screen_xy, 6, 1)

            ax, ay = self.dots[idx].screen_xy if idx < len(self.dots) else (W//2, H//2)

            if state == "wait" and idx < len(self.dots):
                stab_n, stab_frac = _fix_status(stab_q)
                R = 36
                if stab_frac > 0.0:
                    sweep = stab_frac * 2 * math.pi
                    pygame.draw.arc(
                        surf, CYAN,
                        pygame.Rect(ax-R, ay-R, 2*R, 2*R),
                        math.pi/2 - sweep, math.pi/2, 4)
                surf.blit(font.render(
                    f"  {idx+1}/{len(self.dots)}  — stare at the dot",
                    True, GREY), (16, 16 + MSIZE + MPAD))
                surf.blit(font_s.render(
                    "SPACE=force  R=redo  ESC=abort", True, DONE),
                    (16, 34 + MSIZE + MPAD))
                surf.blit(font_s.render(
                    "Keep all 4 corner markers visible in the scene camera",
                    True, DONE), (16, 52 + MSIZE + MPAD))
                if _H_s2s is None and get_scene_frame is not None:
                    surf.blit(font_s.render(
                        "Waiting for scene lock before capture", True, WARN),
                        (16, 70 + MSIZE + MPAD))
                elif t_lock_start is not None:
                    hold_frac = min(1.0, (now - t_lock_start) / LOCK_HOLD_S)
                    surf.blit(font_s.render(
                        f"Locked — hold steady {int(hold_frac * 100)}%", True, CYAN),
                        (16, 70 + MSIZE + MPAD))
                else:
                    surf.blit(font_s.render(
                        "Acquire a steady fixation", True, DONE),
                        (16, 70 + MSIZE + MPAD))

            elif state == "collecting":
                n_l  = len(self.dots[idx].left_samples)  if idx < len(self.dots) else 0
                n_r  = len(self.dots[idx].right_samples) if idx < len(self.dots) else 0
                pct  = min(100, int(max(n_l, n_r) / self.SAMPLES * 100))
                sweep = pct / 100 * 2 * math.pi
                pygame.draw.arc(
                    surf, ACT,
                    pygame.Rect(ax-28, ay-28, 56, 56),
                    math.pi/2 - sweep, math.pi/2, 5)
                surf.blit(font.render(f"Collecting {pct}%  (L:{n_l} R:{n_r})",
                                      True, ACT),
                          (16, 16 + MSIZE + MPAD))
                surf.blit(font_s.render(
                    f"Need >= {min_eye_samples} samples per expected eye",
                    True, DONE), (16, 34 + MSIZE + MPAD))

            # ArUco / scene HUD
            aruco_col = (50, 210, 90) if _H_s2s is not None else WARN
            aruco_txt = ("ArUco ✓  screen mapped" if _H_s2s is not None
                         else ("ArUco searching…" if ARUCO_AVAILABLE
                               else "ArUco unavailable"))
            surf.blit(font_s.render(aruco_txt, True, aruco_col),
                      (W//2 - 80, 8))
            if blob_tries > 0:
                det_pct = int(blob_hits / blob_tries * 100)
                surf.blit(font_s.render(f"Blob: {det_pct}%", True, WARN),
                          (W - 130, 8))

            pygame.display.flip()

        pygame.quit()

        valid = [d for d in self.dots
                 if (d.left_mean is not None or d.right_mean is not None)]
        if len(valid) < 6:
            print(f"Calibration failed — too few valid points ({len(valid)}).")
            return False

        n_scene = sum(1 for d in valid if d.scene_norm is not None)
        aruco_ok = self.has_homo
        print(f"  Scene positions: {n_scene}/{len(valid)} "
              f"({'via ArUco homography' if aruco_ok else 'via blob/none'})")
        if blob_tries > 0:
            print(f"  Blob detection: "
                  f"{int(blob_hits/blob_tries*100)}%  "
                  f"({blob_hits}/{blob_tries} frames)")
        if get_scene_frame is not None and n_scene < max(4, len(valid) // 2):
            print("Calibration failed — scene camera did not lock onto the "
                  "screen markers reliably. Reposition the headset so all four "
                  "corner markers are visible and retry.")
            return False

        self._fit(valid)
        self.save(save_path)
        qual = ("Excellent" if self.loo_px < 20
                else "Good" if self.loo_px < 50
                else "OK")
        print(f"Calibration complete — LOO: "
              f"{self.loo_px:.1f} px ({qual})")
        return True

    # ── scene dot detection ───────────────────────────────────────────────────

    @staticmethod
    def _find_blob_in_scene(frame_bgr: np.ndarray
                             ) -> Optional[Tuple[float, float]]:
        """
        Detect the bright-green calibration dot in the scene camera frame.
        Returns (u/W, v/H) normalised coordinates if found, else None.
        No fallback — missing = None.
        """
        hsv  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, _DOT_HSV_LO, _DOT_HSV_HI)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(
                                    cv2.MORPH_ELLIPSE, (5, 5)))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
        fh, fw = frame_bgr.shape[:2]
        if cnts:
            best = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(best) > 20:
                M = cv2.moments(best)
                if M["m00"] > 0:
                    u = M["m10"] / M["m00"] / fw
                    v = M["m01"] / M["m00"] / fh
                    return float(u), float(v)
        return None

    # ── fitting ──────────────────────────────────────────────────────────────

    @staticmethod
    def _robust_mean(samples: List[np.ndarray]) -> np.ndarray:
        arr = np.array(samples)
        if len(arr) < 4:
            return arr.mean(axis=0)
        for ax in range(arr.shape[1]):
            q1, q3 = np.percentile(arr[:, ax], [25, 75])
            iqr    = q3 - q1
            keep   = (arr[:, ax] >= q1 - 1.5*iqr) & (arr[:, ax] <= q3 + 1.5*iqr)
            arr    = arr[keep]
            if len(arr) == 0:
                return np.array(samples).mean(axis=0)
        return arr.mean(axis=0)

    @staticmethod
    def _make_pipe(degree: int) -> "Pipeline":
        return Pipeline([
            ("poly",  PolynomialFeatures(degree=degree, include_bias=True)),
            ("scale", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-4, 4, 20))),
        ])

    @staticmethod
    def _norm_range(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        lo  = X.min(axis=0)
        hi  = X.max(axis=0)
        span = hi - lo
        span[span < 1e-9] = 1.0
        return lo, hi, 2.0 * (X - lo) / span - 1.0

    @staticmethod
    def _apply_range(X: np.ndarray, lo: np.ndarray,
                     hi: np.ndarray) -> np.ndarray:
        span = hi - lo
        span[span < 1e-9] = 1.0
        return 2.0 * (X - lo) / span - 1.0

    # ── Pupil Labs exact 2D polynomial (from gazer_2d.py) ────────────────────
    @staticmethod
    def _pl_features(xy: np.ndarray) -> np.ndarray:
        """
        Pupil Labs polynomial feature set per eye:
            [x, y, x·y, x², y², (x·y)²]  → 6 features per eye
        Mirrors Model2D._polynomial_features() from Pupil Labs source.
        """
        x = xy[:, 0:1]
        y = xy[:, 1:2]
        return np.hstack([x, y, x * y, x**2, y**2, (x * y)**2])

    @staticmethod
    def _pl_binocular_features(xl: np.ndarray,
                                xr: np.ndarray) -> np.ndarray:
        """Stack left + right PL features → 12 columns."""
        return np.hstack([GazeCalibration._pl_features(xl),
                          GazeCalibration._pl_features(xr)])

    @staticmethod
    def _fit_pl_reg(X: np.ndarray, Y: np.ndarray,
                    outlier_px: float, ref_wh: Tuple[float, float]
                    ) -> "LinearRegression":
        """
        Fit LinearRegression with iterative outlier removal.
        Mirrors Model2D.fit(outlier_removal_iterations=1) from Pupil Labs.
        """
        reg = LinearRegression(fit_intercept=True)
        reg.fit(X, Y)
        # one round of outlier removal
        errs = np.linalg.norm((reg.predict(X) - Y)
                               * np.array(ref_wh), axis=1)
        keep = errs < outlier_px
        if keep.sum() >= 4 and keep.sum() < len(X):
            reg = LinearRegression(fit_intercept=True)
            reg.fit(X[keep], Y[keep])
        return reg

    def _fit(self, valid: List["_CalDot"]):
        if not SKLEARN_AVAILABLE:
            print("WARNING: scikit-learn missing — calibration not fitted.")
            return

        # ── Determine targets ─────────────────────────────────────────────
        # Use scene_norm if available (ArUco or blob), else screen_norm.
        # Pupil Labs always fits pupil → SCENE coords directly.
        has_scene_all = all(d.scene_norm is not None for d in valid)
        if has_scene_all:
            Y = np.array([d.scene_norm for d in valid], dtype=np.float64)
            ref_wh = (float(self.scene_w or self.screen_w),
                      float(self.scene_h or self.screen_h))
            print(f"  Fitting to scene-camera coordinates  "
                  f"(ref {ref_wh[0]:.0f}×{ref_wh[1]:.0f})")
        else:
            # Fallback: screen normalised coords
            Y = np.array([[d.screen_xy[0] / self.screen_w,
                           d.screen_xy[1] / self.screen_h]
                          for d in valid], dtype=np.float64)
            ref_wh = (float(self.screen_w), float(self.screen_h))
            n_miss = sum(1 for d in valid if d.scene_norm is None)
            print(f"  Fitting to screen coordinates "
                  f"({n_miss} dots without scene position)")

        # ── Build per-eye feature matrices ────────────────────────────────
        # Pupil Labs binocular model: X = [left_x, left_y, right_x, right_y]
        has_left  = [d for d in valid if d.left_mean  is not None]
        has_right = [d for d in valid if d.right_mean is not None]
        has_bino  = [d for d in valid
                     if d.left_mean is not None and d.right_mean is not None]

        OUTLIER_PX = 45.0  # stricter than Pupil Labs for maximum accuracy

        if len(has_bino) >= 6:
            idx_b  = [valid.index(d) for d in has_bino]
            X_bl   = np.array([d.left_mean  for d in has_bino], dtype=np.float64)
            X_br   = np.array([d.right_mean for d in has_bino], dtype=np.float64)
            X_bino = self._pl_binocular_features(X_bl, X_br)
            Y_bino = Y[idx_b]
            self._bino_reg = self._fit_pl_reg(
                X_bino, Y_bino, OUTLIER_PX, ref_wh)
            print(f"  Binocular model: {len(has_bino)} points")

        if len(has_left) >= 4:
            idx_l  = [valid.index(d) for d in has_left]
            X_left = self._pl_features(
                np.array([d.left_mean for d in has_left], dtype=np.float64))
            self._left_reg = self._fit_pl_reg(
                X_left, Y[idx_l], OUTLIER_PX, ref_wh)

        if len(has_right) >= 4:
            idx_r   = [valid.index(d) for d in has_right]
            X_right = self._pl_features(
                np.array([d.right_mean for d in has_right], dtype=np.float64))
            self._right_reg = self._fit_pl_reg(
                X_right, Y[idx_r], OUTLIER_PX, ref_wh)

        # ── LOO error ──────────────────────────────────────────────────────
        if len(has_bino) >= 6:
            errs = []
            idx_b = [valid.index(d) for d in has_bino]
            Xb = np.array([np.hstack([d.left_mean, d.right_mean])
                           for d in has_bino], dtype=np.float64)
            Xb_feat = self._pl_binocular_features(Xb[:, :2], Xb[:, 2:])
            Yb = Y[idx_b]
            N  = len(has_bino)
            for i in range(N):
                mi = np.ones(N, dtype=bool); mi[i] = False
                reg_loo = LinearRegression(fit_intercept=True)
                reg_loo.fit(Xb_feat[mi], Yb[mi])
                pred = reg_loo.predict(Xb_feat[i:i+1])[0]
                eu = (pred[0] - Yb[i, 0]) * ref_wh[0]
                ev = (pred[1] - Yb[i, 1]) * ref_wh[1]
                errs.append(math.hypot(eu, ev))
                has_bino[i].loo_err = errs[-1]
            self.loo_px = float(np.mean(errs))

        self.is_fitted = True

    # ── prediction ───────────────────────────────────────────────────────────

    def predict(self, left_norm: Optional[np.ndarray],
                right_norm: Optional[np.ndarray]
                ) -> Optional[Tuple[float, float]]:
        """
        Main prediction entry point — mirrors Pupil Labs Gazer2D.predict().

        Priority:
          1. Binocular model  (both eyes available)
          2. Monocular left
          3. Monocular right

        Returns (u, v) ∈ [0,1]²  in the coordinate space the model was
        calibrated to (scene camera norm when ArUco was detected, else screen norm).
        """
        if not self.is_fitted:
            return None

        def _clip(v):
            return (float(np.clip(v[0], 0.0, 1.0)),
                    float(np.clip(v[1], 0.0, 1.0)))

        # binocular
        if (left_norm is not None and right_norm is not None
                and self._bino_reg is not None):
            xl = np.asarray(left_norm,  dtype=np.float64).reshape(1, -1)
            xr = np.asarray(right_norm, dtype=np.float64).reshape(1, -1)
            X  = self._pl_binocular_features(xl, xr)
            return _clip(self._bino_reg.predict(X)[0])

        # monocular left
        if left_norm is not None and self._left_reg is not None:
            xl = np.asarray(left_norm, dtype=np.float64).reshape(1, -1)
            X  = self._pl_features(xl)
            return _clip(self._left_reg.predict(X)[0])

        # monocular right
        if right_norm is not None and self._right_reg is not None:
            xr = np.asarray(right_norm, dtype=np.float64).reshape(1, -1)
            X  = self._pl_features(xr)
            return _clip(self._right_reg.predict(X)[0])

        return None

    def predict_scene(self, norm_pos: np.ndarray,
                      use_gpr: bool = False
                      ) -> Optional[Tuple[float, float]]:
        """
        Legacy / convenience wrapper that accepts binocular mean norm_pos.
        Splits into L=R=norm_pos and calls predict().
        """
        if not self.is_fitted:
            return None
        p = np.asarray(norm_pos, dtype=np.float64).reshape(1, -1)
        if p.shape[1] == 2:
            return self.predict(p[0], p[0])
        return None

    def predict_screen(self, norm_pos: np.ndarray
                       ) -> Optional[Tuple[float, float]]:
        """Alias for predict_scene (both map to calibrated target space)."""
        return self.predict_scene(norm_pos)

    def predict_scene_3d(self, phi_theta: np.ndarray
                          ) -> Optional[Tuple[float, float]]:
        """3D gaze angle prediction (stub — use predict() at runtime)."""
        return None

    # ── persistence ──────────────────────────────────────────────────────────

    def save(self, path: str = CAL_PATH):
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"Calibration saved → {path}")

    @classmethod
    def load(cls, path: str = CAL_PATH) -> "GazeCalibration":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        loo = getattr(obj, "loo_px", getattr(obj, "loo_scene_px", float("inf")))
        homo = "homo" if getattr(obj, "has_homo", False) else "screen-poly"
        print(f"Calibration loaded ← {path}  LOO={loo:.1f}px  [{homo}]")
        return obj


def _binocular_norm(result_l: Optional["PupilResult"],
                    result_r: Optional["PupilResult"],
                    frame_w: int, frame_h: int,
                    conf_thresh: float = 0.20) -> Optional[np.ndarray]:
    """
    Binocular-average normalised pupil position from two PupilResults.
    Returns (2,) array ∈ [0,1]² or None if below confidence.
    """
    pts = []
    for r in (result_l, result_r):
        if r and r.detected and r.confidence >= conf_thresh:
            pts.append(np.array([r.center[0] / max(frame_w, 1),
                                  r.center[1] / max(frame_h, 1)],
                                 dtype=np.float64))
    return np.mean(pts, axis=0) if pts else None


# ─────────────────────────────────────────────────────────────────────────────
# Gaze heatmap accumulator
# ─────────────────────────────────────────────────────────────────────────────

class GazeHeatmap:
    """Gaussian-decay density accumulator for gaze points."""

    def __init__(self, W: int = 640, H: int = 400,
                 sigma: float = 40.0, decay: float = 0.97):
        self._map   = np.zeros((H, W), dtype=np.float32)
        self._sigma = sigma
        self._decay = decay
        self.W, self.H = W, H
        # Precompute one normalized Gaussian kernel once instead of
        # blurring a full-frame stamp on every gaze sample.
        k = int(6 * self._sigma) | 1
        base = np.zeros((k, k), dtype=np.float32)
        c = k // 2
        base[c, c] = 1.0
        kernel = cv2.GaussianBlur(base, (k, k), self._sigma)
        mx = float(kernel.max()) if kernel.size else 0.0
        self._kernel = kernel / mx if mx > 0 else kernel
        self._kr = c

    def add(self, x: float, y: float):
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < self.W and 0 <= yi < self.H:
            self._map *= self._decay
            x0 = max(0, xi - self._kr)
            y0 = max(0, yi - self._kr)
            x1 = min(self.W, xi + self._kr + 1)
            y1 = min(self.H, yi + self._kr + 1)
            kx0 = x0 - (xi - self._kr)
            ky0 = y0 - (yi - self._kr)
            kx1 = kx0 + (x1 - x0)
            ky1 = ky0 + (y1 - y0)
            self._map[y0:y1, x0:x1] += self._kernel[ky0:ky1, kx0:kx1]

    def render_rgb(self) -> np.ndarray:
        m = self._map
        m = m / m.max() if m.max() > 0 else m
        return cv2.cvtColor(
            cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET),
            cv2.COLOR_BGR2RGB)


# ─────────────────────────────────────────────────────────────────────────────
# I-DT fixation classifier  (Salvucci & Goldberg 2000)
# ─────────────────────────────────────────────────────────────────────────────

class FixationClassifier:
    DISP_THRESH_PX = 35.0
    MIN_DUR_S      = 0.10

    def __init__(self):
        self._win: Deque[Tuple[float, Tuple[float, float]]] = collections.deque()
        self.state = "BLINK"

    def update(self, t: float,
                gaze: Optional[Tuple[float, float]]) -> str:
        if gaze is None:
            self._win.clear()
            self.state = "BLINK"
            return self.state
        self._win.append((t, gaze))
        cutoff = t - self.MIN_DUR_S
        while self._win and self._win[0][0] < cutoff:
            self._win.popleft()
        if len(self._win) < 2:
            return self.state
        pts  = np.array([p for _, p in self._win])
        disp = (pts[:, 0].max() - pts[:, 0].min() +
                pts[:, 1].max() - pts[:, 1].min())
        self.state = "FIXATION" if disp < self.DISP_THRESH_PX else "SACCADE"
        return self.state


# ─────────────────────────────────────────────────────────────────────────────
# PupilCam  (identical to all_cameras_rerun.py)
# ─────────────────────────────────────────────────────────────────────────────

class PupilCam:
    def __init__(self, uid, resolution=(192, 192), target_fps=120):
        self.uid            = uid
        self.resolution     = resolution
        self.target_fps     = target_fps
        self._cap           = None
        self.controls: dict = {}
        self.mode           = None
        self.available_modes: list = []
        self.mode_index     = 0

    def open(self) -> bool:
        if not PUPIL_AVAILABLE:
            return False
        try:
            devices = uvc.device_list()
            if not next((d for d in devices if d["uid"] == self.uid), None):
                return False
            self._cap = uvc.Capture(self.uid)
            seen = set()
            self.available_modes = []
            for m in sorted(self._cap.available_modes,
                            key=lambda m: (m.width * m.height, m.fps)):
                key = (m.width, m.height, m.fps)
                if key not in seen:
                    seen.add(key)
                    self.available_modes.append(m)
            best = None
            for m in self.available_modes:
                if m.width == self.resolution[0] and m.height == self.resolution[1]:
                    if best is None or abs(m.fps - self.target_fps) < abs(best.fps - self.target_fps):
                        best = m
            if best is None:
                best = self.available_modes[-1]
            self._cap.frame_mode = best
            self.mode            = best
            self.mode_index      = self.available_modes.index(best)
            print(f"    Mode: {best.width}x{best.height} @ {best.fps} fps")
            self.controls = {c.display_name: c for c in self._cap.controls}
            self._set("Gamma",                 200)
            self._set("Auto Exposure Mode",      8)
            self._set("Auto Exposure Priority",  0)
            self._set("Absolute Exposure Time", 32)
            return True
        except Exception as e:
            print(f"    UVC open failed: {e}")
            return False

    def _set(self, name: str, val) -> bool:
        if name not in self.controls:
            return False
        with contextlib.redirect_stderr(_io.StringIO()):
            try:
                self.controls[name].value = val
                return True
            except Exception:
                return False

    def get_val(self, name: str):
        if name not in self.controls:
            return None
        try:
            return self.controls[name].value
        except Exception:
            return None

    def set_control(self, name: str, val) -> bool:
        return self._set(name, val)

    def get_frame(self) -> Optional[np.ndarray]:
        if self._cap is None:
            return None
        try:
            return self._cap.get_frame_robust().bgr
        except Exception:
            return None

    def set_mode(self, index: int) -> bool:
        if self._cap is None or index >= len(self.available_modes):
            return False
        try:
            mode = self.available_modes[index]
            self._cap.frame_mode = mode
            self.mode       = mode
            self.mode_index = index
            return True
        except Exception as e:
            print(f"    Mode change failed: {e}")
            return False

    def cycle_mode(self, direction: int = 1) -> None:
        if not self.available_modes:
            return
        new_idx = (self.mode_index + direction) % len(self.available_modes)
        if self.set_mode(new_idx):
            m = self.available_modes[new_idx]
            rprint(f"  Mode: {m.width}x{m.height} @ {m.fps} fps")

    def set_exposure(self, value: int) -> None:
        self._set("Auto Exposure Mode",     1)
        self._set("Absolute Exposure Time", max(1, min(500, int(value))))

    def set_auto_exposure(self) -> None:
        self._set("Auto Exposure Mode",      8)
        self._set("Auto Exposure Priority",  0)
        self._set("Absolute Exposure Time", 32)

    def set_gamma(self, value: int) -> None:
        self._set("Gamma", max(100, min(500, int(value))))

    def print_controls(self, label: str = "") -> None:
        print(f"\n{'─'*60}")
        if label:
            print(f"  {label}")
        print(f"  {'Control':<35} {'Value':>8}  {'Min':>6}  {'Max':>6}")
        print(f"  {'─'*35}  {'─'*6}  {'─'*6}  {'─'*6}")
        for name, ctrl in sorted(self.controls.items()):
            try:
                print(f"  {name:<35} {ctrl.value:>8}  {ctrl.min_val:>6}  {ctrl.max_val:>6}")
            except Exception as e:
                print(f"  {name:<35}   (error: {e})")
        print(f"{'─'*60}\n")

    def close(self) -> None:
        if self._cap:
            self._cap.close()
            self._cap = None


# ─────────────────────────────────────────────────────────────────────────────
# Key reader
# ─────────────────────────────────────────────────────────────────────────────

def rprint(*args, **kwargs):
    import io
    buf = io.StringIO()
    print(*args, **kwargs, file=buf)
    sys.stdout.write(buf.getvalue().replace("\n", "\r\n"))
    sys.stdout.flush()


class KeyReader:
    def __init__(self):
        self._key     = None
        self._lock    = threading.Lock()
        self._running = True
        self._old     = None
        fd = sys.stdin.fileno()
        try:
            self._old = termios.tcgetattr(fd)
            tty.setraw(fd)
        except Exception:
            self._old = None
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        fd = sys.stdin.fileno()
        while self._running:
            try:
                if select.select([sys.stdin], [], [], 0.05)[0]:
                    ch = sys.stdin.read(1)
                    with self._lock:
                        self._key = ch
            except Exception:
                time.sleep(0.05)

    def get(self):
        with self._lock:
            k, self._key = self._key, None
            return k

    def stop(self):
        self._running = False
        if self._old is not None:
            try:
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old)
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# Rerun blueprint
# ─────────────────────────────────────────────────────────────────────────────

def make_blueprint(has_left: bool, has_right: bool, has_scene: bool,
                   has_gaze: bool = False) -> rrb.Blueprint:
    eye_panels = []
    if has_left:
        eye_panels.append(
            rrb.Vertical(
                rrb.Spatial2DView(name="Eye L", origin="/eye/left/frame"),
                rrb.TimeSeriesView(name="Eye L — metrics",
                                   contents=["/eye/left/diameter",
                                             "/eye/left/confidence",
                                             "/eye/left/fps"]),
                row_shares=[3, 1],
            )
        )
    if has_right:
        eye_panels.append(
            rrb.Vertical(
                rrb.Spatial2DView(name="Eye R", origin="/eye/right/frame"),
                rrb.TimeSeriesView(name="Eye R — metrics",
                                   contents=["/eye/right/diameter",
                                             "/eye/right/confidence",
                                             "/eye/right/fps"]),
                row_shares=[3, 1],
            )
        )

    if has_scene:
        scene_panels = [rrb.Spatial2DView(name="Scene", origin="/scene/frame")]
        scene_col = rrb.Vertical(
            *scene_panels,
            rrb.TimeSeriesView(name="Scene — metrics",
                               contents=["/scene/pupil/diameter", "/scene/fps"]),
            row_shares=[3, 1],
        )
    else:
        scene_col = None

    settings = rrb.TextDocumentView(name="Settings", contents=["settings"])

    columns = []
    if scene_col:
        columns.append(scene_col)
    if eye_panels:
        columns.extend(eye_panels)
    columns.append(settings)

    n = len(columns)
    if n == 1:
        main = columns[0]
    else:
        shares = [3] + [2] * (n - 2) + [2]
        main = rrb.Horizontal(*columns, column_shares=shares[:n])

    return rrb.Blueprint(main, collapse_panels=True)


def build_settings_md(pupil_cams, selected, flip_l, flip_r,
                      debug_overlay, scene_idx, scene_rotate,
                      gaze_cal=None) -> str:
    lines = ["# Geo Pupil Detector\n\n"]
    lines.append("## Gaze Calibration\n")
    if gaze_cal is not None and gaze_cal.is_fitted:
        loo = getattr(gaze_cal, "loo_px", float("inf"))
        lines.append("| | |\n|---|---|\n")
        lines.append(f"| **Status** | ✅ Fitted |\n")
        lines.append(f"| **LOO error** | {loo:.1f} px |\n")
        lines.append(f"| **Poly mapper** | ✅ |\n")
        lines.append(f"| **Homography** | {'✅' if getattr(gaze_cal,'has_homo',False) else '—'} |\n")
        lines.append(f"| **3D mapper** | {'✅' if getattr(gaze_cal,'has_3d',False) else '—'} |\n")
        lines.append(f"| **Screen** | {gaze_cal.screen_w}×{gaze_cal.screen_h} |\n\n")
    else:
        lines.append("*Not calibrated — run with `--calibrate`*\n\n")
    lines.append("## Pipeline\n")
    lines.append("1. CLAHE → Glint-fill\n")
    lines.append("2. Dynamic dark threshold + morphology\n")
    lines.append("3. Contour scoring (circularity × darkness × temporal)\n")
    lines.append("4. Canny edges → `fitEllipseAMS` refinement\n")
    lines.append("5. Geometric validation + EMA smoothing\n\n")

    lines.append("## Scene Camera\n")
    lines.append(f"| | |\n|---|---|\n")
    lines.append(f"| **Index** | {scene_idx} |\n")
    lines.append(f"| **Rotate** | {scene_rotate} |\n\n")

    for i, cam in enumerate(pupil_cams):
        sel = " ◀" if i == selected else ""
        lines.append(f"## IR Cam {i}{sel}\n")
        if cam.mode:
            lines.append(f"**Mode:** {cam.mode.width}×{cam.mode.height} @ {cam.mode.fps} fps\n\n")
        if hasattr(cam, "available_modes"):
            lines.append("| # | Res | FPS | |\n|---|-----|----:|---|\n")
            for idx, m in enumerate(cam.available_modes):
                lines.append(f"| {idx} | {m.width}×{m.height} | {m.fps} | "
                              f"{'◀' if idx == cam.mode_index else ''} |\n")
            lines.append("\n")
        lines.append("| Control | Value | Min | Max |\n|---------|------:|----:|----:|\n")
        for name, ctrl in sorted(cam.controls.items()):
            try:
                lines.append(f"| {name} | {ctrl.value} | {ctrl.min_val} | {ctrl.max_val} |\n")
            except Exception:
                lines.append(f"| {name} | — | — | — |\n")
        lines.append("\n")

    lines.append(f"## Misc\n| | |\n|---|---|\n")
    lines.append(f"| Flip L | {flip_l} |\n")
    lines.append(f"| Flip R | {flip_r} |\n")
    lines.append(f"| Debug overlay | {debug_overlay} |\n\n")

    lines.append("## Keys\n| Key | Action |\n|-----|--------|\n")
    for k, v in [
        ("q / ESC", "quit"),
        ("d",       "toggle debug overlay"),
        ("1 / 2",   "select IR cam 0 / 1"),
        ("+ / -",   "exposure ±5"),
        ("g / G",   "gamma ±10"),
        ("a",       "auto exposure toggle"),
        ("m / M",   "cycle mode fwd / back"),
        ("l / r",   "flip left / right"),
        ("f",       "flip both"),
        ("0–9",     "exposure preset"),
    ]:
        lines.append(f"| `{k}` | {v} |\n")
    return "".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Geometric pupil detector → Rerun")
    parser.add_argument("--scene",        type=int, default=1,
                        help="Scene camera AVFoundation index")
    parser.add_argument("--left",         type=int, default=0)
    parser.add_argument("--right",        type=int, default=1)
    parser.add_argument("--scene-rotate", choices=["cw", "ccw", "180", "none"],
                        default="180")
    parser.add_argument("--resolution",   default="192x192")
    parser.add_argument("--fps",          type=int, default=120)
    parser.add_argument("--exposure",     type=int, default=8)
    parser.add_argument("--single",       action="store_true",
                        help="Left eye only")
    parser.add_argument("--no-scene",     action="store_true",
                        help="Skip scene camera")
    parser.add_argument("--calibrate",    action="store_true",
                        help="Run gaze calibration UI then stream")
    parser.add_argument("--load-cal",     action="store_true",
                        help="Load saved calibration and stream gaze")
    parser.add_argument("--gpr",          action="store_true",
                        help="Use GPR mapper (more accurate, ~10 ms/prediction)")
    parser.add_argument("--3d",           dest="use_3d", action="store_true",
                        help="Enable Swirski+Dierkes 3D gaze model (more accurate)")
    parser.add_argument("--cal-path",     default=CAL_PATH,
                        help=f"Calibration file (default: {CAL_PATH})")
    args = parser.parse_args()

    scene_index  = args.scene
    do_rotate    = args.scene_rotate != "none"
    rotate_code  = ROTATE_MAP.get(args.scene_rotate)

    # ── Scene camera ──────────────────────────────────────────────────────────
    scene_cap  = None
    has_scene  = False
    haar_finder = HaarEyeFinder()

    if not args.no_scene:
        print(f"Opening scene camera (index {scene_index})...")
        scene_cap = cv2.VideoCapture(scene_index, cv2.CAP_AVFOUNDATION)
        for _ in range(10):
            scene_cap.read()
        ret, test = scene_cap.read()
        if not ret:
            print(f"  WARNING: Cannot open scene camera {scene_index}.")
            scene_cap = None
        else:
            has_scene = True
            print(f"  {test.shape[1]}x{test.shape[0]}")

    # ── IR pupil cameras ──────────────────────────────────────────────────────
    cam_left  = None
    cam_right = None
    has_left  = False
    has_right = False

    if PUPIL_AVAILABLE:
        try:
            rw, rh = [int(x) for x in args.resolution.lower().split("x")]
        except ValueError:
            print(f"ERROR: Invalid resolution '{args.resolution}'")
            sys.exit(1)

        all_devs   = uvc.device_list()
        pupil_devs = [d for d in all_devs if "Pupil" in d.get("name", "")]
        print(f"\nFound {len(pupil_devs)} Pupil IR camera(s):")
        for i, d in enumerate(pupil_devs):
            print(f"  [{i}]  {d['name']}")

        if args.left < len(pupil_devs):
            print(f"Opening left eye (Pupil {args.left})...")
            cam_left  = PupilCam(uid=pupil_devs[args.left]["uid"],
                                 resolution=(rw, rh), target_fps=args.fps)
            has_left  = cam_left.open()
            if not has_left:
                print("  WARNING: Left cam failed. Try sudo.")
                cam_left = None

        if not args.single and args.right < len(pupil_devs) and args.right != args.left:
            print(f"Opening right eye (Pupil {args.right})...")
            cam_right = PupilCam(uid=pupil_devs[args.right]["uid"],
                                 resolution=(rw, rh), target_fps=args.fps)
            has_right = cam_right.open()
            if not has_right:
                print("  WARNING: Right cam failed.")
                cam_right = None
    else:
        print("Pupil IR cameras disabled (uvc not installed).")

    pupil_cams = [c for c in [cam_left, cam_right] if c is not None]
    selected   = 0
    flip_l     = False
    flip_r     = False
    debug_overlay = False
    exposures  = [cam.get_val("Absolute Exposure Time") or 32 for cam in pupil_cams]
    gammas     = [cam.get_val("Gamma") or 200               for cam in pupil_cams]
    auto_exps  = [True] * len(pupil_cams)

    if args.exposure and pupil_cams:
        for i, cam in enumerate(pupil_cams):
            cam.set_exposure(args.exposure)
            exposures[i] = args.exposure
            auto_exps[i] = False
    elif pupil_cams:
        for cam in pupil_cams:
            cam.set_auto_exposure()

    # ── Geometric detectors (one per IR cam) ──────────────────────────────────
    det_left  = GeoDetector(label="left")
    det_right = GeoDetector(label="right")

    # ── 3D gaze models (optional, --3d) ───────────────────────────────────────
    model3d_l: Optional[GazeModel3D] = GazeModel3D() if args.use_3d else None
    model3d_r: Optional[GazeModel3D] = GazeModel3D() if args.use_3d else None

    # ── Rerun — start early so camera preview is visible before calibration ───
    rr.init("Humonos-GeoPupil", spawn=True)
    # Initial blueprint (no gaze panels yet; updated after calibration if needed)
    rr.send_blueprint(make_blueprint(has_left, has_right, has_scene,
                                     has_gaze=False))
    rr.log("settings",
           rr.TextDocument(
               build_settings_md(pupil_cams, selected, flip_l, flip_r,
                                 debug_overlay, scene_index, args.scene_rotate),
               media_type="text/markdown"),
           static=True)

    t_start = time.time()

    # ── Gaze calibration ──────────────────────────────────────────────────────
    gaze_cal: Optional[GazeCalibration] = None
    _cal_result_l: list = [None]
    _cal_result_r: list = [None]
    _cal_scene_f: list = [None]
    _cal_frame_w = [192]
    _cal_frame_h = [192]

    def _run_calibration() -> Optional[GazeCalibration]:
        if not PYGAME_AVAILABLE:
            rprint("  Calibration unavailable: pygame not installed.")
            return None
        if not SKLEARN_AVAILABLE:
            rprint("  Calibration unavailable: scikit-learn not installed.")
            return None
        if not (has_left or has_right):
            rprint("  Calibration unavailable: no IR cameras.")
            return None

        _cal_result_l[0] = None
        _cal_result_r[0] = None
        _cal_scene_f[0] = None
        _cal_frame_w[0] = 192
        _cal_frame_h[0] = 192

        _cal_running = threading.Event()
        _cal_running.set()

        def _cal_feed():
            """Detection + Rerun preview thread that runs during calibration."""
            _fps_l = FpsCounter(window=30)
            _fps_r = FpsCounter(window=30)
            _fps_s = FpsCounter(window=20)
            _eye_log_dt = 1.0 / 30.0
            _scene_log_dt = 1.0 / 20.0
            _last_cal_left_log = 0.0
            _last_cal_right_log = 0.0
            _last_cal_scene_log = 0.0
            while _cal_running.is_set():
                t_now = time.time() - t_start
                rr.set_time("time", duration=t_now)

                if has_left and cam_left:
                    f = cam_left.get_frame()
                    if f is not None:
                        f = cv2.rotate(f, cv2.ROTATE_180)
                        if flip_l:
                            f = cv2.rotate(f, cv2.ROTATE_180)
                        _cal_frame_w[0] = f.shape[1]
                        _cal_frame_h[0] = f.shape[0]
                        res = det_left.detect(f)
                        _cal_result_l[0] = res
                        if model3d_l and res.detected and res.ellipse:
                            model3d_l.update(res.ellipse)
                        vis = det_left.draw_overlay(f, res,
                                                    debug=debug_overlay,
                                                    fps=_fps_l.tick())
                        if (t_now - _last_cal_left_log) >= _eye_log_dt:
                            rr.log("eye/left/frame",
                                   rr.Image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)))
                            _last_cal_left_log = t_now
                        if res.detected:
                            rr.log("eye/left/confidence",
                                   rr.Scalars(res.confidence))

                if has_right and cam_right:
                    f = cam_right.get_frame()
                    if f is not None:
                        f = cv2.rotate(f, cv2.ROTATE_180)
                        if flip_r:
                            f = cv2.rotate(f, cv2.ROTATE_180)
                        _cal_frame_w[0] = f.shape[1]
                        _cal_frame_h[0] = f.shape[0]
                        res = det_right.detect(f)
                        _cal_result_r[0] = res
                        if model3d_r and res.detected and res.ellipse:
                            model3d_r.update(res.ellipse)
                        vis = det_right.draw_overlay(f, res,
                                                     debug=debug_overlay,
                                                     fps=_fps_r.tick())
                        if (t_now - _last_cal_right_log) >= _eye_log_dt:
                            rr.log("eye/right/frame",
                                   rr.Image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)))
                            _last_cal_right_log = t_now
                        if res.detected:
                            rr.log("eye/right/confidence",
                                   rr.Scalars(res.confidence))

                if has_scene and scene_cap is not None:
                    ret, sf = scene_cap.read()
                    if ret:
                        if do_rotate and rotate_code is not None:
                            sf = cv2.rotate(sf, rotate_code)
                        _cal_scene_f[0] = sf
                        if (t_now - _last_cal_scene_log) >= _scene_log_dt:
                            rr.log("scene/frame",
                                   rr.Image(cv2.cvtColor(sf, cv2.COLOR_BGR2RGB)))
                            rr.log("scene/fps", rr.Scalars(_fps_s.tick()))
                            _last_cal_scene_log = t_now

                time.sleep(0.002)

        print("\nStarting camera preview in Rerun — open Rerun now.")
        print("Press ESC in the calibration window to cancel.\n")
        th = threading.Thread(target=_cal_feed, daemon=True)
        th.start()
        time.sleep(0.35)

        def _get_pupils_raw():
            return (_cal_result_l[0], _cal_result_r[0])

        def _get_scene():
            return _cal_scene_f[0]

        def _get_gaze3d():
            pts = []
            for m in (model3d_l, model3d_r):
                if m and m.gaze_phi_theta:
                    pts.append(np.array(m.gaze_phi_theta))
            return np.mean(pts, axis=0) if pts else None

        new_cal = GazeCalibration()
        if has_scene and scene_cap is not None:
            new_cal.scene_w = int(scene_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            new_cal.scene_h = int(scene_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok = new_cal.run(
            _get_pupils_raw,
            get_scene_frame=(_get_scene if has_scene else None),
            get_gaze3d=(_get_gaze3d if args.use_3d else None),
            expect_left=has_left,
            expect_right=has_right,
            save_path=args.cal_path,
        )
        _cal_running.clear()
        th.join(timeout=0.5)
        return new_cal if ok and new_cal.is_fitted else None

    if args.load_cal:
        if os.path.exists(args.cal_path):
            gaze_cal = GazeCalibration.load(args.cal_path)
        else:
            print(f"No calibration file found at {args.cal_path}. "
                  f"Run calibration with the `c` key.")
    elif args.calibrate:
        print("Startup calibration is disabled; press `c` after launch to calibrate.")

    has_gaze   = gaze_cal is not None and gaze_cal.is_fitted

    # Shared gaze point (norm_pos → screen pixel), written by pupil_thread
    _last_gaze: list = [None]     # Optional[Tuple[float,float]]

    # Update blueprint and settings now that we know whether gaze is available
    rr.send_blueprint(make_blueprint(has_left, has_right, has_scene,
                                     has_gaze=has_gaze))
    rr.log("settings",
           rr.TextDocument(
               build_settings_md(pupil_cams, selected, flip_l, flip_r,
                                 debug_overlay, scene_index, args.scene_rotate,
                                 gaze_cal=gaze_cal),
               media_type="text/markdown"),
           static=True)

    stop_event   = threading.Event()
    pause_streams = threading.Event()
    fps_scene    = FpsCounter(window=30)
    fps_left     = FpsCounter(window=60)
    fps_right    = FpsCounter(window=60)
    SCENE_LOG_DT = 1.0 / 20.0
    EYE_LOG_DT   = 1.0 / 30.0
    _last_scene_log_t = [0.0]
    _last_left_log_t  = [0.0]
    _last_right_log_t = [0.0]

    # ── Scene thread ──────────────────────────────────────────────────────────
    def scene_thread():
        while not stop_event.is_set():
            if pause_streams.is_set():
                time.sleep(0.01)
                continue
            if scene_cap is None:
                time.sleep(0.05)
                continue
            ret, frame = scene_cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            if do_rotate and rotate_code is not None:
                frame = cv2.rotate(frame, rotate_code)

            cur_fps = fps_scene.tick()
            if debug_overlay:
                detections = haar_finder.detect(frame)
                vis = haar_finder.draw_overlay(frame, detections,
                                              debug=debug_overlay,
                                              fps=cur_fps)
            else:
                detections = []
                vis = frame.copy()

            # Overlay gaze point directly on scene frame in scene coordinates
            scene_norm_gaze = _last_gaze[0]   # (su, sv) in [0,1]² or None
            if scene_norm_gaze is not None:
                fh_s, fw_s = vis.shape[:2]
                gx = int(scene_norm_gaze[0] * fw_s)
                gy = int(scene_norm_gaze[1] * fh_s)
                if 0 <= gx < fw_s and 0 <= gy < fh_s:
                    # Outer ring
                    cv2.circle(vis, (gx, gy), 24, (0, 80, 255), 2, cv2.LINE_AA)
                    # Cross-hair lines
                    cv2.line(vis, (gx-30, gy), (gx+30, gy),
                             (0, 80, 255), 1, cv2.LINE_AA)
                    cv2.line(vis, (gx, gy-30), (gx, gy+30),
                             (0, 80, 255), 1, cv2.LINE_AA)
                    # Centre dot
                    cv2.circle(vis, (gx, gy), 4, (0, 200, 255), -1, cv2.LINE_AA)

            t_now = time.time() - t_start
            if (t_now - _last_scene_log_t[0]) >= SCENE_LOG_DT:
                rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
                rr.set_time("time", duration=t_now)
                rr.log("scene/frame",  rr.Image(rgb))
                rr.log("scene/fps",    rr.Scalars(cur_fps))
                _last_scene_log_t[0] = t_now

            for d in detections:
                p = d["pupil"]
                if p.detected:
                    rr.log("scene/pupil/diameter", rr.Scalars(p.diameter))

    # ── IR pupil thread ───────────────────────────────────────────────────────
    def pupil_thread():
        while not stop_event.is_set():
            if pause_streams.is_set():
                time.sleep(0.005)
                continue
            t_now = time.time() - t_start
            rr.set_time("time", duration=t_now)

            result_l: Optional[PupilResult] = None
            result_r: Optional[PupilResult] = None

            if has_left and cam_left:
                frame_l = cam_left.get_frame()
                if frame_l is not None:
                    frame_l = cv2.rotate(frame_l, cv2.ROTATE_180)
                    if flip_l:
                        frame_l = cv2.rotate(frame_l, cv2.ROTATE_180)

                    cur_fps_l = fps_left.tick()
                    result_l  = det_left.detect(frame_l)
                    vis_l     = det_left.draw_overlay(frame_l, result_l,
                                                      debug=debug_overlay,
                                                      fps=cur_fps_l)
                    if (t_now - _last_left_log_t[0]) >= EYE_LOG_DT:
                        rr.log("eye/left/frame", rr.Image(cv2.cvtColor(vis_l, cv2.COLOR_BGR2RGB)))
                        rr.log("eye/left/fps",   rr.Scalars(cur_fps_l))
                        _last_left_log_t[0] = t_now
                    if result_l.detected:
                        rr.log("eye/left/diameter",   rr.Scalars(result_l.diameter))
                        rr.log("eye/left/confidence", rr.Scalars(result_l.confidence))
                        rr.log("eye/left/center_x",   rr.Scalars(result_l.center[0]))
                        rr.log("eye/left/center_y",   rr.Scalars(result_l.center[1]))

            if has_right and cam_right:
                frame_r = cam_right.get_frame()
                if frame_r is not None:
                    frame_r = cv2.rotate(frame_r, cv2.ROTATE_180)
                    if flip_r:
                        frame_r = cv2.rotate(frame_r, cv2.ROTATE_180)

                    cur_fps_r = fps_right.tick()
                    result_r  = det_right.detect(frame_r)
                    vis_r     = det_right.draw_overlay(frame_r, result_r,
                                                       debug=debug_overlay,
                                                       fps=cur_fps_r)
                    if (t_now - _last_right_log_t[0]) >= EYE_LOG_DT:
                        rr.log("eye/right/frame", rr.Image(cv2.cvtColor(vis_r, cv2.COLOR_BGR2RGB)))
                        rr.log("eye/right/fps",   rr.Scalars(cur_fps_r))
                        _last_right_log_t[0] = t_now
                    if result_r.detected:
                        rr.log("eye/right/diameter",   rr.Scalars(result_r.diameter))
                        rr.log("eye/right/confidence", rr.Scalars(result_r.confidence))
                        rr.log("eye/right/center_x",   rr.Scalars(result_r.center[0]))
                        rr.log("eye/right/center_y",   rr.Scalars(result_r.center[1]))

            # ── 3D gaze model update ──────────────────────────────────────────
            if args.use_3d:
                if result_l is not None and result_l.detected and result_l.ellipse:
                    model3d_l.update(result_l.ellipse)
                if result_r is not None and result_r.detected and result_r.ellipse:
                    model3d_r.update(result_r.ellipse)

            # ── Gaze mapping (Pupil Labs-style binocular predict) ─────────────
            if has_gaze and gaze_cal is not None:
                fw_l = (frame_l.shape[1] if has_left  and result_l is not None else 192)
                fh_l = (frame_l.shape[0] if has_left  and result_l is not None else 192)
                fw_r = (frame_r.shape[1] if has_right and result_r is not None else 192)
                fh_r = (frame_r.shape[0] if has_right and result_r is not None else 192)

                # Per-eye normalised positions (Pupil Labs style)
                left_norm  = (np.array([result_l.center[0] / max(fw_l, 1),
                                         result_l.center[1] / max(fh_l, 1)])
                              if result_l is not None
                              and result_l.detected
                              and result_l.confidence >= 0.25 else None)
                right_norm = (np.array([result_r.center[0] / max(fw_r, 1),
                                         result_r.center[1] / max(fh_r, 1)])
                              if result_r is not None
                              and result_r.detected
                              and result_r.confidence >= 0.25 else None)

                # Use Pupil Labs binocular polynomial
                scene_norm: Optional[Tuple[float, float]] = \
                    gaze_cal.predict(left_norm, right_norm)

                # Adaptive EMA: keep some smoothing, but avoid the sluggish
                # feel from a very low floor after calibration.
                prev = _last_gaze[0]
                if scene_norm is not None and prev is not None:
                    dx = scene_norm[0] - prev[0]
                    dy = scene_norm[1] - prev[1]
                    speed = math.hypot(dx, dy)
                    alpha = min(1.0, 0.35 + speed * 10.0)  # 0.35…1.0
                    scene_norm = (prev[0] + alpha * dx,
                                  prev[1] + alpha * dy)
                _last_gaze[0] = scene_norm   # (su, sv) in [0,1]²

                if scene_norm is not None:
                    su, sv = scene_norm

                    # Keep only the core scene-gaze signals.
                    rr.log("gaze/x", rr.Scalars(su))
                    rr.log("gaze/y", rr.Scalars(sv))

    if has_scene:
        threading.Thread(target=scene_thread, daemon=True).start()
    if has_left or has_right:
        threading.Thread(target=pupil_thread, daemon=True).start()

    # ── Key loop ──────────────────────────────────────────────────────────────
    keys              = KeyReader()
    settings_dirty    = False
    last_settings_upd = 0.0
    rprint("\nRunning. Keys: q=quit  c=calibrate  d=debug  1/2=cam  +/-=exposure  "
           "g/G=gamma  a=auto  m/M=mode  l/r/f=flip  0-9=preset\n")

    try:
        while True:
            k = keys.get()

            if k in ("q", "\x1b"):
                break

            elif k == "c":
                pause_streams.set()
                _last_gaze[0] = None
                rprint("  Pausing live streams for calibration...")
                time.sleep(0.15)
                new_cal = _run_calibration()
                pause_streams.clear()
                if new_cal is not None:
                    gaze_cal = new_cal
                    has_gaze = True
                    rr.send_blueprint(make_blueprint(has_left, has_right, has_scene,
                                                     has_gaze=True))
                    rr.set_time("time", duration=time.time() - t_start)
                    rr.log("settings",
                           rr.TextDocument(
                               build_settings_md(pupil_cams, selected, flip_l, flip_r,
                                                 debug_overlay, scene_index,
                                                 args.scene_rotate,
                                                 gaze_cal=gaze_cal),
                               media_type="text/markdown"))
                    rprint("  Calibration updated.")
                else:
                    has_gaze = gaze_cal is not None and gaze_cal.is_fitted
                    rr.send_blueprint(make_blueprint(has_left, has_right, has_scene,
                                                     has_gaze=has_gaze))
                    rprint("  Calibration cancelled or failed.")
                settings_dirty = True

            elif k == "d":
                debug_overlay = not debug_overlay
                rprint(f"  Debug overlay: {debug_overlay}")
                settings_dirty = True

            elif k == "p":
                for i, cam in enumerate(pupil_cams):
                    cam.print_controls(f"Cam {i}")

            elif k == "1":
                selected = 0; settings_dirty = True
                rprint("  Selected: cam 0 (left)")
            elif k == "2" and len(pupil_cams) > 1:
                selected = 1; settings_dirty = True
                rprint("  Selected: cam 1 (right)")

            elif k == "+" and pupil_cams:
                exposures[selected] = min(500, exposures[selected] + 5)
                pupil_cams[selected].set_exposure(exposures[selected])
                auto_exps[selected] = False
                rprint(f"  Cam {selected} exposure: {exposures[selected]}")
                settings_dirty = True

            elif k == "-" and pupil_cams:
                exposures[selected] = max(1, exposures[selected] - 5)
                pupil_cams[selected].set_exposure(exposures[selected])
                auto_exps[selected] = False
                rprint(f"  Cam {selected} exposure: {exposures[selected]}")
                settings_dirty = True

            elif k == "g" and pupil_cams:
                gammas[selected] = min(500, gammas[selected] + 10)
                pupil_cams[selected].set_gamma(gammas[selected])
                rprint(f"  Cam {selected} gamma: {gammas[selected]}")
                settings_dirty = True

            elif k == "G" and pupil_cams:
                gammas[selected] = max(100, gammas[selected] - 10)
                pupil_cams[selected].set_gamma(gammas[selected])
                rprint(f"  Cam {selected} gamma: {gammas[selected]}")
                settings_dirty = True

            elif k == "a" and pupil_cams:
                auto_exps[selected] = not auto_exps[selected]
                if auto_exps[selected]:
                    pupil_cams[selected].set_auto_exposure()
                    exposures[selected] = 32
                    rprint(f"  Cam {selected} auto ON")
                else:
                    pupil_cams[selected].set_exposure(exposures[selected])
                    rprint(f"  Cam {selected} manual: {exposures[selected]}")
                settings_dirty = True

            elif k == "m" and pupil_cams:
                pupil_cams[selected].cycle_mode(+1)
                settings_dirty = True
            elif k == "M" and pupil_cams:
                pupil_cams[selected].cycle_mode(-1)
                settings_dirty = True

            elif k == "l":
                flip_l = not flip_l
                rprint(f"  Flip L: {flip_l}"); settings_dirty = True
            elif k == "r":
                flip_r = not flip_r
                rprint(f"  Flip R: {flip_r}"); settings_dirty = True
            elif k == "f":
                flip_l = flip_r = not flip_l
                rprint(f"  Flip both: {flip_l}"); settings_dirty = True

            elif k and k.isdigit() and pupil_cams:
                pct = int(k) / 9.0 if k != "0" else 0.0
                val = max(1, int(1 + pct * 499))
                exposures[selected] = val
                pupil_cams[selected].set_exposure(val)
                auto_exps[selected] = False
                rprint(f"  Cam {selected} preset {k}: exposure={val}")
                settings_dirty = True

            now = time.time()
            if settings_dirty and (now - last_settings_upd) > 1.0:
                rr.set_time("time", duration=now - t_start)
                rr.log("settings",
                       rr.TextDocument(
                           build_settings_md(pupil_cams, selected, flip_l, flip_r,
                                             debug_overlay, scene_index,
                                             args.scene_rotate,
                                             gaze_cal=gaze_cal),
                           media_type="text/markdown"))
                last_settings_upd = now
                settings_dirty    = False

            time.sleep(0.005)

    finally:
        stop_event.set()
        keys.stop()
        if scene_cap:
            scene_cap.release()
        if cam_left:
            cam_left.close()
        if cam_right:
            cam_right.close()
        print("Stopped.")


if __name__ == "__main__":
    main()
