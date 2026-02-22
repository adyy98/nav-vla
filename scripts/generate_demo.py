"""Generate synthetic demo assets for the Nav VLA project.

Produces:
- assets/floor_plan.png: Labeled floor plan with navigation graph
- assets/demo.gif: Animated side-by-side (floor plan + FPV) navigation

All data is fully synthetic — no model downloads or external datasets.
"""

from __future__ import annotations

import math
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Ensure the project root is on sys.path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from app.action_decoder import ActionDecoder, NavigationPlan
from app.nav_graph import NavigationGraph
from app.scene_encoder import SceneEncoder
from app.visualizer import NavVisualizer, ROOM_COLORS


# ---------------------------------------------------------------------------
# Dark theme constants
# ---------------------------------------------------------------------------
_BG_HEX = "#1e1e2e"
_BG_BGR = (46, 30, 30)
_TEXT_COLOR = (230, 230, 230)


# ---------------------------------------------------------------------------
# Floor plan generation
# ---------------------------------------------------------------------------

def build_apartment_graph() -> tuple[NavigationGraph, dict[int, dict]]:
    """Build a 5-room apartment navigation graph with known positions.

    Returns
    -------
    graph : NavigationGraph
        The topological navigation graph.
    room_info : dict
        Mapping of node_id -> dict with keys: rect (x, y, w, h in meters),
        room_type, landmarks.
    """
    rooms = [
        {
            "room_type": "living_room",
            "position": (2.0, 2.0),
            "landmarks": ["sofa", "TV"],
            "rect": (0.5, 0.5, 3.0, 3.0),
        },
        {
            "room_type": "kitchen",
            "position": (6.0, 2.0),
            "landmarks": ["fridge", "stove"],
            "rect": (4.5, 0.5, 3.0, 3.0),
        },
        {
            "room_type": "hallway",
            "position": (4.0, 4.5),
            "landmarks": ["door"],
            "is_doorway": True,
            "rect": (3.0, 3.8, 2.0, 1.5),
        },
        {
            "room_type": "bedroom",
            "position": (2.0, 7.0),
            "landmarks": ["bed", "wardrobe"],
            "rect": (0.5, 5.5, 3.0, 3.0),
        },
        {
            "room_type": "bathroom",
            "position": (6.0, 7.0),
            "landmarks": ["sink", "shower"],
            "rect": (4.5, 5.5, 3.0, 3.0),
        },
    ]
    connections = [(0, 2), (1, 2), (2, 3), (2, 4), (0, 1), (3, 4)]

    graph_rooms = []
    room_info: dict[int, dict] = {}
    for i, r in enumerate(rooms):
        graph_rooms.append({
            "room_type": r["room_type"],
            "position": r["position"],
            "landmarks": r.get("landmarks", []),
            "is_doorway": r.get("is_doorway", False),
        })
        room_info[i] = {
            "rect": r["rect"],
            "room_type": r["room_type"],
            "landmarks": r.get("landmarks", []),
        }

    graph = NavigationGraph.from_floor_plan(graph_rooms, connections)
    return graph, room_info


def render_floor_plan_matplotlib(
    graph: NavigationGraph,
    room_info: dict[int, dict],
    highlight_path: list[int] | None = None,
    robot_pos: tuple[float, float] | None = None,
    robot_heading: float = 0.0,
    figsize: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Render the floor plan using matplotlib with dark theme.

    Returns a BGR numpy array.
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize, facecolor=_BG_HEX)
    ax.set_facecolor(_BG_HEX)
    ax.set_aspect("equal")

    # Room color map (matplotlib RGB, 0-1)
    room_color_map = {
        "kitchen": (0.3, 0.7, 0.3),
        "bedroom": (0.25, 0.47, 0.7),
        "bathroom": (0.25, 0.7, 0.7),
        "living_room": (0.86, 0.78, 0.24),
        "hallway": (0.5, 0.5, 0.5),
        "dining_room": (0.86, 0.55, 0.3),
    }

    # Draw room rectangles
    for nid, info in room_info.items():
        rx, ry, rw, rh = info["rect"]
        color = room_color_map.get(info["room_type"], (0.5, 0.5, 0.5))
        rect = plt.Rectangle(
            (rx, ry), rw, rh,
            linewidth=2,
            edgecolor="white",
            facecolor=(*color, 0.4),
        )
        ax.add_patch(rect)

        # Room label
        label = info["room_type"].replace("_", " ").title()
        ax.text(
            rx + rw / 2, ry + rh / 2, label,
            ha="center", va="center",
            color="white", fontsize=9, fontweight="bold",
        )

        # Landmark labels
        if info["landmarks"]:
            lm_text = ", ".join(info["landmarks"])
            ax.text(
                rx + rw / 2, ry + rh / 2 - 0.4, f"[{lm_text}]",
                ha="center", va="center",
                color="#cccccc", fontsize=7, fontstyle="italic",
            )

    # Draw edges
    edges = graph.get_edges()
    seen: set[tuple[int, int]] = set()
    for edge in edges:
        pair = (min(edge.from_id, edge.to_id), max(edge.from_id, edge.to_id))
        if pair in seen:
            continue
        seen.add(pair)
        n1 = graph.get_node(edge.from_id)
        n2 = graph.get_node(edge.to_id)
        ax.plot(
            [n1.position[0], n2.position[0]],
            [n1.position[1], n2.position[1]],
            color="#888888", linewidth=1.5, zorder=2,
        )

    # Highlight path
    if highlight_path and len(highlight_path) > 1:
        for i in range(len(highlight_path) - 1):
            n1 = graph.get_node(highlight_path[i])
            n2 = graph.get_node(highlight_path[i + 1])
            ax.annotate(
                "",
                xy=n2.position, xytext=n1.position,
                arrowprops=dict(
                    arrowstyle="->",
                    color="#ff9500",
                    lw=3,
                ),
                zorder=5,
            )

    # Draw nodes
    for node in graph.get_nodes():
        marker = "D" if node.is_doorway else "o"
        color = "yellow" if (highlight_path and node.node_id in highlight_path) else "white"
        size = 80 if node.is_doorway else 60
        ax.scatter(
            node.position[0], node.position[1],
            marker=marker, s=size, c=color,
            edgecolors="white", linewidths=0.5, zorder=4,
        )

    # Draw robot
    if robot_pos is not None:
        tri_size = 0.3
        dx = tri_size * math.cos(robot_heading)
        dy = tri_size * math.sin(robot_heading)
        ax.annotate(
            "",
            xy=(robot_pos[0] + dx, robot_pos[1] + dy),
            xytext=robot_pos,
            arrowprops=dict(arrowstyle="-|>", color="#00ff66", lw=2.5),
            zorder=6,
        )
        ax.scatter(
            robot_pos[0], robot_pos[1],
            marker="o", s=100, c="#00ff66",
            edgecolors="white", linewidths=1, zorder=6,
        )

    ax.set_xlim(-0.5, 9.0)
    ax.set_ylim(-0.5, 9.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_title(
        "Nav VLA — Apartment Floor Plan",
        color="white", fontsize=14, fontweight="bold", pad=15,
    )

    fig.tight_layout()

    # Convert to numpy array
    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    img = np.asarray(buf)
    plt.close(fig)

    # RGBA -> BGR
    bgr = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    return bgr


def generate_synthetic_fpv(
    room_type: str, width: int = 400, height: int = 300
) -> np.ndarray:
    """Generate a synthetic first-person view for a room.

    Creates a simple perspective rendering with colored walls and
    landmark rectangles.
    """
    bgr_color = ROOM_COLORS.get(room_type, (100, 100, 100))
    image = np.full((height, width, 3), _BG_BGR, dtype=np.uint8)

    # Ceiling
    ceil_color = tuple(max(0, c - 40) for c in bgr_color)
    pts_ceil = np.array([
        [0, 0], [width, 0],
        [int(width * 0.7), int(height * 0.3)],
        [int(width * 0.3), int(height * 0.3)],
    ], np.int32)
    cv2.fillPoly(image, [pts_ceil], ceil_color)

    # Floor
    floor_color = tuple(min(255, c + 30) for c in bgr_color)
    pts_floor = np.array([
        [0, height], [width, height],
        [int(width * 0.7), int(height * 0.7)],
        [int(width * 0.3), int(height * 0.7)],
    ], np.int32)
    cv2.fillPoly(image, [pts_floor], floor_color)

    # Left wall
    pts_left = np.array([
        [0, 0], [int(width * 0.3), int(height * 0.3)],
        [int(width * 0.3), int(height * 0.7)], [0, height],
    ], np.int32)
    cv2.fillPoly(image, [pts_left], bgr_color)

    # Right wall
    pts_right = np.array([
        [width, 0], [int(width * 0.7), int(height * 0.3)],
        [int(width * 0.7), int(height * 0.7)], [width, height],
    ], np.int32)
    cv2.fillPoly(image, [pts_right], bgr_color)

    # Back wall
    back_color = tuple(min(255, c + 15) for c in bgr_color)
    cv2.rectangle(
        image,
        (int(width * 0.3), int(height * 0.3)),
        (int(width * 0.7), int(height * 0.7)),
        back_color, -1,
    )

    # Landmark shapes
    landmark_specs: dict[str, list[tuple[float, float, float, float, tuple[int, int, int], str]]] = {
        "kitchen": [
            (0.35, 0.35, 0.12, 0.35, (200, 200, 200), "fridge"),
            (0.55, 0.50, 0.10, 0.20, (100, 100, 180), "stove"),
        ],
        "bedroom": [
            (0.35, 0.50, 0.30, 0.18, (180, 140, 100), "bed"),
            (0.32, 0.32, 0.08, 0.35, (140, 120, 80), "wardrobe"),
        ],
        "bathroom": [
            (0.40, 0.45, 0.12, 0.10, (220, 220, 220), "sink"),
            (0.55, 0.35, 0.10, 0.30, (200, 220, 220), "shower"),
        ],
        "living_room": [
            (0.35, 0.52, 0.28, 0.12, (120, 100, 80), "sofa"),
            (0.42, 0.33, 0.16, 0.10, (60, 60, 60), "TV"),
        ],
        "hallway": [
            (0.43, 0.32, 0.14, 0.36, (140, 120, 100), "door"),
        ],
    }

    for rx, ry, rw, rh, color, label in landmark_specs.get(room_type, []):
        x1 = int(rx * width)
        y1 = int(ry * height)
        x2 = int((rx + rw) * width)
        y2 = int((ry + rh) * height)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(image, (x1, y1), (x2, y2), (200, 200, 200), 1)
        cv2.putText(
            image, label,
            (x1 + 2, y1 + 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA,
        )

    # Room label overlay
    cv2.putText(
        image,
        room_type.replace("_", " ").title(),
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA,
    )

    return image


# ---------------------------------------------------------------------------
# Animation helpers
# ---------------------------------------------------------------------------

def interpolate_position(
    p1: tuple[float, float], p2: tuple[float, float], t: float
) -> tuple[float, float]:
    """Linearly interpolate between two positions."""
    return (p1[0] + (p2[0] - p1[0]) * t, p1[1] + (p2[1] - p1[1]) * t)


def generate_demo_gif(
    graph: NavigationGraph,
    room_info: dict[int, dict],
    path: list[int],
    plan: NavigationPlan,
    output_path: str,
    fps: int = 4,
    steps_per_segment: int = 6,
) -> None:
    """Generate the demo GIF showing navigation animation.

    Left panel: floor plan with moving robot
    Right panel: FPV at current/next node with navigation arrows

    Parameters
    ----------
    graph : NavigationGraph
    room_info : dict
    path : list[int]
    plan : NavigationPlan
    output_path : str
    fps : int
    steps_per_segment : int
    """
    encoder = SceneEncoder()
    visualizer = NavVisualizer()
    frames: list[Image.Image] = []

    target_w = 400
    target_h = 400

    for seg_idx in range(len(path) - 1):
        n1 = graph.get_node(path[seg_idx])
        n2 = graph.get_node(path[seg_idx + 1])

        heading = math.atan2(
            n2.position[1] - n1.position[1],
            n2.position[0] - n1.position[0],
        )

        for step in range(steps_per_segment):
            t = step / max(steps_per_segment - 1, 1)
            pos = interpolate_position(n1.position, n2.position, t)

            # Left: floor plan
            fp_img = render_floor_plan_matplotlib(
                graph, room_info,
                highlight_path=path,
                robot_pos=pos,
                robot_heading=heading,
                figsize=(5, 5),
            )
            fp_resized = cv2.resize(fp_img, (target_w, target_h))

            # Right: FPV (blend between current and next room)
            current_room = n1.room_type if t < 0.5 else n2.room_type
            fpv_img = generate_synthetic_fpv(current_room, target_w, target_h)
            context = encoder.encode(fpv_img)

            # Determine which action to show
            action_idx = min(seg_idx * 2, len(plan.actions) - 1)
            next_action = plan.actions[action_idx] if plan.actions else None
            fpv_overlay = visualizer.draw_first_person_overlay(
                fpv_img, context, next_action
            )
            fpv_resized = cv2.resize(fpv_overlay, (target_w, target_h))

            # Combine side by side
            combined = np.hstack([fp_resized, fpv_resized])

            # Add title bar
            title_bar = np.full((40, combined.shape[1], 3), _BG_BGR, dtype=np.uint8)
            step_text = f"Step {seg_idx + 1}/{len(path) - 1}  |  {n1.room_type} -> {n2.room_type}"
            cv2.putText(
                title_bar, step_text,
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (230, 230, 230), 1, cv2.LINE_AA,
            )
            frame = np.vstack([title_bar, combined])

            # Convert BGR -> RGB for PIL
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))

    # Add a final "arrived" frame
    final_node = graph.get_node(path[-1])
    fp_final = render_floor_plan_matplotlib(
        graph, room_info,
        highlight_path=path,
        robot_pos=final_node.position,
        robot_heading=0.0,
        figsize=(5, 5),
    )
    fp_final_resized = cv2.resize(fp_final, (target_w, target_h))
    fpv_final = generate_synthetic_fpv(final_node.room_type, target_w, target_h)
    ctx_final = encoder.encode(fpv_final)
    stop_action = plan.actions[-1] if plan.actions else None
    fpv_final_overlay = visualizer.draw_first_person_overlay(
        fpv_final, ctx_final, stop_action
    )
    fpv_final_resized = cv2.resize(fpv_final_overlay, (target_w, target_h))
    combined_final = np.hstack([fp_final_resized, fpv_final_resized])
    title_bar_final = np.full((40, combined_final.shape[1], 3), _BG_BGR, dtype=np.uint8)
    cv2.putText(
        title_bar_final, f"ARRIVED at {final_node.room_type.replace('_', ' ').title()}",
        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
        (0, 255, 100), 1, cv2.LINE_AA,
    )
    final_frame = np.vstack([title_bar_final, combined_final])
    final_frame_rgb = cv2.cvtColor(final_frame, cv2.COLOR_BGR2RGB)
    for _ in range(4):  # Hold the final frame
        frames.append(Image.fromarray(final_frame_rgb))

    # Save GIF
    if frames:
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / fps),
            loop=0,
            optimize=True,
        )
        print(f"  Saved {output_path} ({len(frames)} frames)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Generate all demo assets."""
    assets_dir = os.path.join(_PROJECT_ROOT, "assets")
    os.makedirs(assets_dir, exist_ok=True)

    print("Building apartment graph...")
    graph, room_info = build_apartment_graph()

    # --- Static floor plan ---
    print("Rendering floor plan...")
    fp_img = render_floor_plan_matplotlib(graph, room_info, figsize=(8, 8))
    fp_path = os.path.join(assets_dir, "floor_plan.png")
    cv2.imwrite(fp_path, fp_img)
    print(f"  Saved {fp_path}")

    # --- Demo navigation: "go to the kitchen" ---
    print("Planning navigation: 'go to the kitchen'...")
    instruction = "go to the kitchen"

    # Start from living_room (node 0)
    start_id = 0
    goal_id = graph.resolve_goal(instruction)
    path = graph.find_path(start_id, goal_id)
    print(f"  Path: {path}")

    decoder = ActionDecoder()
    plan = decoder.decode(graph, path, current_heading=0.0)
    print(f"  Actions: {len(plan.actions)}, Distance: {plan.total_distance:.2f}m")
    for i, action in enumerate(plan.actions):
        print(f"    {i + 1}. {action.action} ({action.magnitude:.1f}) — {action.expected_observation}")

    # --- Animated demo GIF ---
    print("Generating demo GIF...")
    gif_path = os.path.join(assets_dir, "demo.gif")
    generate_demo_gif(graph, room_info, path, plan, gif_path)

    # --- Floor plan with highlighted path ---
    print("Rendering floor plan with path...")
    fp_path_img = render_floor_plan_matplotlib(
        graph, room_info,
        highlight_path=path,
        robot_pos=graph.get_node(start_id).position,
        robot_heading=0.0,
        figsize=(8, 8),
    )
    fp_with_path = os.path.join(assets_dir, "floor_plan_with_path.png")
    cv2.imwrite(fp_with_path, fp_path_img)
    print(f"  Saved {fp_with_path}")

    print("\nDone! All assets generated in:", assets_dir)


if __name__ == "__main__":
    main()
