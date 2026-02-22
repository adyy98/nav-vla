"""Visualization utilities for navigation graphs, floor plans, and actions.

Renders floor plans with robot overlays, action sequence diagrams,
and first-person view annotations using OpenCV and matplotlib.
"""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from app.action_decoder import Action, NavigationAction, NavigationPlan
from app.nav_graph import NavigationGraph, NavNode
from app.scene_encoder import SceneContext


# Dark theme colors (BGR for OpenCV).
_BG_COLOR = (46, 30, 30)  # #1e1e2e
_TEXT_COLOR = (230, 230, 230)
_GRID_COLOR = (60, 50, 50)
_PATH_COLOR = (0, 180, 255)  # orange
_PATH_HIGHLIGHT = (0, 255, 255)  # yellow
_NODE_COLOR = (200, 200, 200)
_EDGE_COLOR = (120, 120, 120)
_ROBOT_COLOR = (0, 255, 100)  # green

# Room type → BGR color mapping.
ROOM_COLORS: dict[str, tuple[int, int, int]] = {
    "kitchen": (80, 180, 80),       # green
    "bedroom": (180, 120, 60),      # blue
    "bathroom": (180, 180, 60),     # cyan
    "living_room": (60, 200, 220),  # yellow
    "hallway": (130, 130, 130),     # gray
    "dining_room": (80, 140, 220),  # orange
}


class NavVisualizer:
    """Renders navigation visualizations onto OpenCV images."""

    def __init__(
        self,
        canvas_width: int = 800,
        canvas_height: int = 600,
        margin: int = 60,
    ) -> None:
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.margin = margin

    def draw_floor_plan(
        self,
        graph: NavigationGraph,
        highlight_path: list[int] | None = None,
        robot_position: tuple[float, float] | None = None,
        robot_heading: float = 0.0,
        room_rects: dict[int, tuple[int, int, int, int]] | None = None,
    ) -> np.ndarray:
        """Draw a top-down floor plan with navigation graph overlay.

        Parameters
        ----------
        graph : NavigationGraph
            The navigation graph to visualize.
        highlight_path : list[int] | None
            Node IDs to highlight as the active path.
        robot_position : tuple[float, float] | None
            (x, y) position to draw the robot.
        robot_heading : float
            Robot heading in radians.
        room_rects : dict | None
            Mapping of node_id -> (x, y, w, h) for room rectangles
            in pixel coordinates. If None, computed from node positions.

        Returns
        -------
        np.ndarray
            BGR image of the floor plan.
        """
        canvas = np.full(
            (self.canvas_height, self.canvas_width, 3),
            _BG_COLOR,
            dtype=np.uint8,
        )

        nodes = graph.get_nodes()
        edges = graph.get_edges()

        if not nodes:
            return canvas

        # Compute coordinate transform
        positions = [n.position for n in nodes]
        xs = [p[0] for p in positions]
        ys = [p[1] for p in positions]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        x_range = max(x_max - x_min, 1.0)
        y_range = max(y_max - y_min, 1.0)
        scale_x = (self.canvas_width - 2 * self.margin) / x_range
        scale_y = (self.canvas_height - 2 * self.margin) / y_range
        scale = min(scale_x, scale_y)

        def world_to_pixel(pos: tuple[float, float]) -> tuple[int, int]:
            px = int(self.margin + (pos[0] - x_min) * scale)
            py = int(self.margin + (pos[1] - y_min) * scale)
            return px, py

        # Draw room rectangles
        room_size = max(30, int(scale * 0.8))
        for node in nodes:
            if node.is_doorway:
                continue
            px, py = world_to_pixel(node.position)
            color = ROOM_COLORS.get(node.room_type, (100, 100, 100))

            if room_rects and node.node_id in room_rects:
                rx, ry, rw, rh = room_rects[node.node_id]
                cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), color, -1)
                cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), (255, 255, 255), 1)
                label_x = rx + 5
                label_y = ry + 15
            else:
                half = room_size // 2
                cv2.rectangle(
                    canvas,
                    (px - half, py - half),
                    (px + half, py + half),
                    color,
                    -1,
                )
                cv2.rectangle(
                    canvas,
                    (px - half, py - half),
                    (px + half, py + half),
                    (255, 255, 255),
                    1,
                )
                label_x = px - half + 3
                label_y = py - half + 12

            # Room label
            label = node.room_type.replace("_", " ").title()
            cv2.putText(
                canvas,
                label,
                (label_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                _TEXT_COLOR,
                1,
                cv2.LINE_AA,
            )

        # Draw edges
        seen_edges: set[tuple[int, int]] = set()
        for edge in edges:
            pair = (min(edge.from_id, edge.to_id), max(edge.from_id, edge.to_id))
            if pair in seen_edges:
                continue
            seen_edges.add(pair)

            p1 = world_to_pixel(graph.get_node(edge.from_id).position)
            p2 = world_to_pixel(graph.get_node(edge.to_id).position)
            cv2.line(canvas, p1, p2, _EDGE_COLOR, 2, cv2.LINE_AA)

        # Draw highlighted path
        if highlight_path and len(highlight_path) > 1:
            for i in range(len(highlight_path) - 1):
                p1 = world_to_pixel(graph.get_node(highlight_path[i]).position)
                p2 = world_to_pixel(graph.get_node(highlight_path[i + 1]).position)
                cv2.line(canvas, p1, p2, _PATH_COLOR, 3, cv2.LINE_AA)

            # Draw path direction arrows
            for i in range(len(highlight_path) - 1):
                p1 = world_to_pixel(graph.get_node(highlight_path[i]).position)
                p2 = world_to_pixel(graph.get_node(highlight_path[i + 1]).position)
                mx = (p1[0] + p2[0]) // 2
                my = (p1[1] + p2[1]) // 2
                angle = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
                arrow_len = 10
                ax = int(mx + arrow_len * math.cos(angle))
                ay = int(my + arrow_len * math.sin(angle))
                cv2.arrowedLine(
                    canvas, (mx, my), (ax, ay), _PATH_HIGHLIGHT, 2,
                    tipLength=0.5,
                )

        # Draw nodes
        for node in nodes:
            px, py = world_to_pixel(node.position)
            color = _NODE_COLOR
            radius = 6

            if highlight_path and node.node_id in highlight_path:
                color = _PATH_HIGHLIGHT
                radius = 8

            if node.is_doorway:
                # Draw doorway as a diamond
                pts = np.array([
                    [px, py - 6],
                    [px + 6, py],
                    [px, py + 6],
                    [px - 6, py],
                ], dtype=np.int32)
                cv2.fillPoly(canvas, [pts], (200, 200, 255))
            else:
                cv2.circle(canvas, (px, py), radius, color, -1, cv2.LINE_AA)

        # Draw robot
        if robot_position is not None:
            rpx, rpy = world_to_pixel(robot_position)
            self._draw_robot(canvas, rpx, rpy, robot_heading)

        return canvas

    def _draw_robot(
        self,
        canvas: np.ndarray,
        px: int,
        py: int,
        heading: float,
        size: int = 14,
    ) -> None:
        """Draw a triangular robot icon at pixel coordinates."""
        # Triangle pointing in heading direction
        tip_x = int(px + size * math.cos(heading))
        tip_y = int(py + size * math.sin(heading))
        left_x = int(px + size * 0.6 * math.cos(heading + 2.4))
        left_y = int(py + size * 0.6 * math.sin(heading + 2.4))
        right_x = int(px + size * 0.6 * math.cos(heading - 2.4))
        right_y = int(py + size * 0.6 * math.sin(heading - 2.4))

        pts = np.array([[tip_x, tip_y], [left_x, left_y], [right_x, right_y]], np.int32)
        cv2.fillPoly(canvas, [pts], _ROBOT_COLOR)
        cv2.polylines(canvas, [pts], True, (255, 255, 255), 1, cv2.LINE_AA)

    def draw_action_sequence(self, plan: NavigationPlan) -> np.ndarray:
        """Draw a horizontal arrow diagram of the action sequence.

        Parameters
        ----------
        plan : NavigationPlan
            The navigation plan to visualize.

        Returns
        -------
        np.ndarray
            BGR image showing the action sequence.
        """
        n_actions = len(plan.actions)
        if n_actions == 0:
            canvas = np.full((100, 400, 3), _BG_COLOR, dtype=np.uint8)
            cv2.putText(
                canvas, "No actions", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, _TEXT_COLOR, 1,
            )
            return canvas

        cell_width = 120
        canvas_w = max(400, n_actions * cell_width + 40)
        canvas_h = 140
        canvas = np.full((canvas_h, canvas_w, 3), _BG_COLOR, dtype=np.uint8)

        action_icons: dict[str, str] = {
            Action.FORWARD.value: "FWD",
            Action.TURN_LEFT.value: "T-L",
            Action.TURN_RIGHT.value: "T-R",
            Action.STOP.value: "STP",
        }

        action_colors: dict[str, tuple[int, int, int]] = {
            Action.FORWARD.value: (0, 200, 0),
            Action.TURN_LEFT.value: (255, 180, 0),
            Action.TURN_RIGHT.value: (0, 180, 255),
            Action.STOP.value: (0, 0, 220),
        }

        for i, nav_action in enumerate(plan.actions):
            cx = 20 + i * cell_width + cell_width // 2
            cy = canvas_h // 2

            color = action_colors.get(nav_action.action, (200, 200, 200))
            icon = action_icons.get(nav_action.action, "?")

            # Draw action box
            bx1 = cx - 35
            by1 = cy - 25
            bx2 = cx + 35
            by2 = cy + 25
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, 2)

            # Draw icon text
            cv2.putText(
                canvas, icon, (bx1 + 5, cy + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
            )

            # Draw magnitude below
            if nav_action.action == Action.FORWARD.value:
                mag_text = f"{nav_action.magnitude:.1f}m"
            elif nav_action.action in (Action.TURN_LEFT.value, Action.TURN_RIGHT.value):
                mag_text = f"{nav_action.magnitude:.0f}deg"
            else:
                mag_text = "STOP"

            cv2.putText(
                canvas, mag_text, (bx1, by2 + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, _TEXT_COLOR, 1, cv2.LINE_AA,
            )

            # Draw arrow to next action
            if i < n_actions - 1:
                cv2.arrowedLine(
                    canvas,
                    (bx2 + 5, cy),
                    (bx2 + cell_width - 75, cy),
                    _TEXT_COLOR,
                    1,
                    tipLength=0.3,
                )

        # Title
        cv2.putText(
            canvas, f"Plan: {n_actions} steps, {plan.total_distance:.1f}m",
            (10, 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, _TEXT_COLOR, 1, cv2.LINE_AA,
        )

        return canvas

    def draw_first_person_overlay(
        self,
        image: np.ndarray,
        context: SceneContext,
        next_action: NavigationAction | None = None,
    ) -> np.ndarray:
        """Overlay navigation information on a first-person view image.

        Parameters
        ----------
        image : np.ndarray
            BGR first-person view image.
        context : SceneContext
            Scene understanding results.
        next_action : NavigationAction | None
            Next action to display as an overlay arrow.

        Returns
        -------
        np.ndarray
            Annotated image.
        """
        overlay = image.copy()
        h, w = overlay.shape[:2]

        # Semi-transparent overlay bar at top
        bar = overlay[0:40, :].copy()
        cv2.rectangle(overlay, (0, 0), (w, 40), (0, 0, 0), -1)
        cv2.addWeighted(bar, 0.3, overlay[0:40, :], 0.7, 0, overlay[0:40, :])

        # Room type label
        label = f"{context.room_type.replace('_', ' ').title()} ({context.confidence:.0%})"
        cv2.putText(
            overlay, label, (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA,
        )

        # Landmark annotations
        for i, landmark in enumerate(context.landmarks[:3]):
            y_pos = 60 + i * 20
            cv2.putText(
                overlay, f"[{landmark}]", (10, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 200, 100), 1, cv2.LINE_AA,
            )

        # Navigation arrow
        if next_action is not None:
            cx, cy = w // 2, h // 2
            arrow_len = min(w, h) // 4

            if next_action.action == Action.FORWARD.value:
                # Green arrow pointing up
                cv2.arrowedLine(
                    overlay,
                    (cx, cy + arrow_len // 2),
                    (cx, cy - arrow_len // 2),
                    (0, 255, 0), 3, tipLength=0.3,
                )
            elif next_action.action == Action.TURN_LEFT.value:
                # Yellow arrow pointing left
                cv2.arrowedLine(
                    overlay,
                    (cx + arrow_len // 2, cy),
                    (cx - arrow_len // 2, cy),
                    (0, 255, 255), 3, tipLength=0.3,
                )
            elif next_action.action == Action.TURN_RIGHT.value:
                # Orange arrow pointing right
                cv2.arrowedLine(
                    overlay,
                    (cx - arrow_len // 2, cy),
                    (cx + arrow_len // 2, cy),
                    (0, 180, 255), 3, tipLength=0.3,
                )
            elif next_action.action == Action.STOP.value:
                # Red square
                sq = 20
                cv2.rectangle(
                    overlay, (cx - sq, cy - sq), (cx + sq, cy + sq),
                    (0, 0, 255), 3,
                )

            # Action label at bottom
            cv2.rectangle(overlay, (0, h - 30), (w, h), (0, 0, 0), -1)
            cv2.putText(
                overlay, next_action.expected_observation[:60],
                (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, _TEXT_COLOR, 1, cv2.LINE_AA,
            )

        return overlay

    def draw_pipeline_composite(
        self,
        floor_plan: np.ndarray,
        fpv: np.ndarray,
        action_sequence: np.ndarray,
    ) -> np.ndarray:
        """Create a 3-panel composite visualization.

        Layout:
        ┌────────────┬────────────┐
        │ Floor Plan  │    FPV     │
        ├────────────┴────────────┤
        │     Action Sequence      │
        └─────────────────────────┘

        Parameters
        ----------
        floor_plan : np.ndarray
            Floor plan image.
        fpv : np.ndarray
            First-person view image.
        action_sequence : np.ndarray
            Action sequence diagram.

        Returns
        -------
        np.ndarray
            Combined composite image.
        """
        target_h = 400
        target_w = 500

        fp_resized = cv2.resize(floor_plan, (target_w, target_h))
        fpv_resized = cv2.resize(fpv, (target_w, target_h))

        top_row = np.hstack([fp_resized, fpv_resized])

        action_w = top_row.shape[1]
        action_resized = cv2.resize(action_sequence, (action_w, 140))

        composite = np.vstack([top_row, action_resized])
        return composite
