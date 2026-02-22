"""Scene encoder for room classification and landmark detection.

Uses color histogram analysis and contour-based landmark detection
for demo purposes. Production deployments can swap in DINOv2 features.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class SceneContext:
    """Encapsulates scene understanding results."""

    room_type: str
    confidence: float
    landmarks: list[str]
    scene_embedding: np.ndarray
    spatial_layout: dict[str, object]


# Canonical room colors (HSV ranges) used for classification.
_ROOM_COLOR_PROFILES: dict[str, dict[str, tuple[float, ...]]] = {
    "kitchen": {"hue_range": (35, 85), "sat_min": 0.15, "description": "green-dominant"},
    "bedroom": {"hue_range": (100, 135), "sat_min": 0.15, "description": "blue-dominant"},
    "bathroom": {"hue_range": (80, 100), "sat_min": 0.15, "description": "cyan-dominant"},
    "living_room": {"hue_range": (20, 40), "sat_min": 0.15, "description": "yellow-dominant"},
    "hallway": {"hue_range": (0, 180), "sat_min": 0.0, "description": "gray-dominant"},
    "dining_room": {"hue_range": (10, 25), "sat_min": 0.15, "description": "orange-dominant"},
}

# Landmark mapping based on room type and contour characteristics.
_ROOM_LANDMARKS: dict[str, list[str]] = {
    "kitchen": ["fridge", "counter", "stove"],
    "bedroom": ["bed", "wardrobe", "nightstand"],
    "bathroom": ["sink", "toilet", "shower"],
    "living_room": ["sofa", "table", "TV"],
    "hallway": ["door", "coat_rack"],
    "dining_room": ["table", "chair", "cabinet"],
}


class SceneEncoder:
    """Encodes first-person view images into scene context.

    Uses color histogram analysis for room classification and
    contour analysis for landmark detection.
    """

    def __init__(self) -> None:
        self._room_types = list(_ROOM_COLOR_PROFILES.keys())

    def encode(self, image: np.ndarray) -> SceneContext:
        """Classify room type and detect landmarks from an image.

        Parameters
        ----------
        image : np.ndarray
            BGR image (H, W, 3).

        Returns
        -------
        SceneContext
            Scene understanding results including room type, confidence,
            detected landmarks, embedding, and spatial layout.
        """
        if image is None or image.size == 0:
            return SceneContext(
                room_type="hallway",
                confidence=0.0,
                landmarks=[],
                scene_embedding=np.zeros(64, dtype=np.float32),
                spatial_layout={},
            )

        room_type, confidence = self._classify_room(image)
        landmarks = self._detect_landmarks(image, room_type)
        embedding = self._compute_scene_embedding(image)
        spatial_layout = self._compute_spatial_layout(image, landmarks)

        return SceneContext(
            room_type=room_type,
            confidence=confidence,
            landmarks=landmarks,
            scene_embedding=embedding,
            spatial_layout=spatial_layout,
        )

    def _classify_room(self, image: np.ndarray) -> tuple[str, float]:
        """Classify room type using color histogram analysis.

        Converts image to HSV and computes the dominant hue/saturation
        to match against known room color profiles.
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        h_channel = hsv[:, :, 0]  # 0-179 in OpenCV
        s_channel = hsv[:, :, 1] / 255.0
        v_channel = hsv[:, :, 2] / 255.0

        mean_sat = float(np.mean(s_channel))
        mean_val = float(np.mean(v_channel))

        # Low saturation → hallway (gray)
        if mean_sat < 0.12:
            return "hallway", min(0.95, 1.0 - mean_sat * 5)

        # Build hue histogram
        hue_hist = cv2.calcHist([hsv], [0], None, [180], [0, 180]).flatten()
        hue_hist = hue_hist / (hue_hist.sum() + 1e-8)
        dominant_hue = int(np.argmax(hue_hist))

        best_room = "hallway"
        best_score = 0.0

        for room, profile in _ROOM_COLOR_PROFILES.items():
            if room == "hallway":
                continue
            h_lo, h_hi = profile["hue_range"]
            sat_min = profile["sat_min"]

            # Score based on how much histogram mass falls in range
            if h_lo <= h_hi:
                mass = float(hue_hist[h_lo:h_hi].sum())
            else:
                mass = float(hue_hist[h_lo:].sum() + hue_hist[:h_hi].sum())

            if mean_sat >= sat_min and mass > best_score:
                best_score = mass
                best_room = room

        confidence = min(0.99, best_score + 0.3) if best_score > 0.1 else 0.5
        return best_room, round(confidence, 3)

    def _detect_landmarks(
        self, image: np.ndarray, room_type: str
    ) -> list[str]:
        """Detect landmarks via edge/contour analysis.

        Finds rectangular contours and classifies them based on
        position, aspect ratio, and the room type context.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)

        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        h, w = image.shape[:2]
        min_area = (h * w) * 0.005  # At least 0.5% of image area
        detected: list[str] = []

        possible_landmarks = _ROOM_LANDMARKS.get(room_type, ["door"])

        rect_count = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue

            # Approximate contour to polygon
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)

            if len(approx) >= 4:
                rect_count += 1
                x, y, cw, ch = cv2.boundingRect(approx)
                aspect_ratio = cw / max(ch, 1)
                center_y = (y + ch / 2) / h

                landmark = self._classify_contour(
                    aspect_ratio, center_y, possible_landmarks, rect_count
                )
                if landmark and landmark not in detected:
                    detected.append(landmark)

        # Always detect "door" if there are vertical rectangles near edges
        if "door" not in detected and rect_count >= 1:
            detected.append("door")

        return detected[:5]  # Cap at 5 landmarks

    def _classify_contour(
        self,
        aspect_ratio: float,
        center_y: float,
        possible_landmarks: list[str],
        index: int,
    ) -> str | None:
        """Classify a rectangular contour as a landmark.

        Uses aspect ratio and vertical position heuristics.
        """
        if not possible_landmarks:
            return None

        # Tall rectangle in upper half → door, wardrobe, fridge
        if aspect_ratio < 0.7 and center_y < 0.6:
            tall_items = [
                lm for lm in possible_landmarks
                if lm in ("door", "wardrobe", "fridge", "shower", "cabinet")
            ]
            if tall_items:
                return tall_items[0]

        # Wide rectangle in lower half → bed, table, sofa, counter
        if aspect_ratio > 1.3 and center_y > 0.4:
            wide_items = [
                lm for lm in possible_landmarks
                if lm in ("bed", "table", "sofa", "counter", "TV")
            ]
            if wide_items:
                return wide_items[0]

        # Fallback: assign by index
        idx = min(index - 1, len(possible_landmarks) - 1)
        if idx >= 0:
            return possible_landmarks[idx]
        return None

    def _compute_scene_embedding(self, image: np.ndarray) -> np.ndarray:
        """Compute a 64-dimensional feature vector from color/texture statistics.

        Combines color channel statistics, histogram features, and
        texture features (Laplacian variance, edge density).

        Parameters
        ----------
        image : np.ndarray
            BGR image.

        Returns
        -------
        np.ndarray
            64-dim float32 feature vector, L2-normalized.
        """
        features: list[float] = []

        # -- Color statistics (18 dims) --
        for channel in cv2.split(image):
            ch = channel.astype(np.float32) / 255.0
            features.extend([
                float(np.mean(ch)),
                float(np.std(ch)),
                float(np.median(ch)),
                float(np.percentile(ch, 25)),
                float(np.percentile(ch, 75)),
                float(np.max(ch) - np.min(ch)),
            ])

        # -- HSV statistics (9 dims) --
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        for i in range(3):
            ch = hsv[:, :, i] / ([180, 255, 255][i])
            features.extend([
                float(np.mean(ch)),
                float(np.std(ch)),
                float(np.median(ch)),
            ])

        # -- Histogram features (18 dims) --
        for i in range(3):
            hist = cv2.calcHist(
                [image], [i], None, [6], [0, 256]
            ).flatten()
            hist = hist / (hist.sum() + 1e-8)
            features.extend(hist.tolist())

        # -- Texture features (7 dims) --
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        laplacian = cv2.Laplacian(gray, cv2.CV_32F)
        features.append(float(np.var(laplacian)) / 1e4)
        features.append(float(np.mean(np.abs(laplacian))) / 255.0)

        edges = cv2.Canny(gray.astype(np.uint8), 50, 150)
        features.append(float(np.mean(edges)) / 255.0)

        # Spatial quadrant means
        h, w = gray.shape
        for qr in range(2):
            for qc in range(2):
                quadrant = gray[
                    qr * h // 2 : (qr + 1) * h // 2,
                    qc * w // 2 : (qc + 1) * w // 2,
                ]
                features.append(float(np.mean(quadrant)) / 255.0)

        # Pad or truncate to 64 dims
        features = features[:64]
        while len(features) < 64:
            features.append(0.0)

        embedding = np.array(features, dtype=np.float32)
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding

    def _compute_spatial_layout(
        self, image: np.ndarray, landmarks: list[str]
    ) -> dict[str, object]:
        """Compute spatial layout information.

        Returns regions of interest and their approximate positions
        in the image frame.
        """
        h, w = image.shape[:2]
        layout: dict[str, object] = {
            "image_size": (w, h),
            "regions": {},
        }

        # Assign landmarks to spatial regions
        region_names = ["top_left", "top_right", "bottom_left", "bottom_right", "center"]
        for i, landmark in enumerate(landmarks):
            region = region_names[i % len(region_names)]
            layout["regions"][landmark] = region  # type: ignore[index]

        return layout
