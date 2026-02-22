"""Streamlit dashboard for the Nav VLA indoor navigation system.

Provides three tabs:
1. Scene Understanding — room classification and landmark detection
2. Navigation Graph — interactive floor plan with pathfinding
3. Full Pipeline — end-to-end language-conditioned navigation
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import streamlit as st

from app.action_decoder import ActionDecoder, NavigationPlan
from app.nav_graph import NavigationGraph
from app.scene_encoder import SceneEncoder
from app.visualizer import NavVisualizer, ROOM_COLORS


st.set_page_config(page_title="Nav VLA", layout="wide")


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------

def _create_sample_floor_plan() -> tuple[NavigationGraph, dict[int, tuple[int, int, int, int]]]:
    """Build a sample 5-room apartment navigation graph.

    Returns the graph and a dictionary mapping node IDs to
    pixel-space room rectangles (x, y, w, h) for visualization.
    """
    rooms = [
        {"room_type": "living_room", "position": (2.0, 2.0), "landmarks": ["sofa", "TV"]},
        {"room_type": "kitchen", "position": (6.0, 2.0), "landmarks": ["fridge", "stove"]},
        {"room_type": "hallway", "position": (4.0, 4.0), "landmarks": ["door"], "is_doorway": True},
        {"room_type": "bedroom", "position": (2.0, 6.0), "landmarks": ["bed", "wardrobe"]},
        {"room_type": "bathroom", "position": (6.0, 6.0), "landmarks": ["sink", "shower"]},
    ]
    connections = [(0, 2), (1, 2), (2, 3), (2, 4), (0, 1), (3, 4)]

    graph = NavigationGraph.from_floor_plan(rooms, connections)
    return graph, {}


def _generate_synthetic_fpv(room_type: str, width: int = 400, height: int = 300) -> np.ndarray:
    """Generate a synthetic first-person view for a room type.

    Creates a simple perspective rendering with colored walls,
    floor, and rectangular landmark shapes.
    """
    bgr_color = ROOM_COLORS.get(room_type, (100, 100, 100))
    image = np.full((height, width, 3), (46, 30, 30), dtype=np.uint8)

    # Ceiling — darker shade
    ceil_color = tuple(max(0, c - 40) for c in bgr_color)
    pts_ceil = np.array([[0, 0], [width, 0], [int(width * 0.7), int(height * 0.3)],
                          [int(width * 0.3), int(height * 0.3)]], np.int32)
    cv2.fillPoly(image, [pts_ceil], ceil_color)

    # Floor — lighter shade
    floor_color = tuple(min(255, c + 30) for c in bgr_color)
    pts_floor = np.array([[0, height], [width, height],
                           [int(width * 0.7), int(height * 0.7)],
                           [int(width * 0.3), int(height * 0.7)]], np.int32)
    cv2.fillPoly(image, [pts_floor], floor_color)

    # Left wall
    pts_left = np.array([[0, 0], [int(width * 0.3), int(height * 0.3)],
                          [int(width * 0.3), int(height * 0.7)], [0, height]], np.int32)
    cv2.fillPoly(image, [pts_left], bgr_color)

    # Right wall
    pts_right = np.array([[width, 0], [int(width * 0.7), int(height * 0.3)],
                           [int(width * 0.7), int(height * 0.7)], [width, height]], np.int32)
    cv2.fillPoly(image, [pts_right], bgr_color)

    # Back wall
    back_color = tuple(min(255, c + 15) for c in bgr_color)
    cv2.rectangle(
        image,
        (int(width * 0.3), int(height * 0.3)),
        (int(width * 0.7), int(height * 0.7)),
        back_color,
        -1,
    )

    # Add landmark rectangles based on room type
    _add_landmark_shapes(image, room_type, width, height)

    return image


def _add_landmark_shapes(
    image: np.ndarray, room_type: str, width: int, height: int
) -> None:
    """Draw simple rectangular shapes representing landmarks."""
    landmarks_spec: dict[str, list[tuple[float, float, float, float, tuple[int, int, int]]]] = {
        "kitchen": [
            (0.35, 0.35, 0.12, 0.35, (200, 200, 200)),  # fridge
            (0.55, 0.50, 0.10, 0.20, (100, 100, 180)),   # stove
        ],
        "bedroom": [
            (0.35, 0.50, 0.30, 0.18, (180, 140, 100)),   # bed
            (0.32, 0.32, 0.08, 0.35, (140, 120, 80)),     # wardrobe
        ],
        "bathroom": [
            (0.40, 0.45, 0.12, 0.10, (220, 220, 220)),   # sink
            (0.55, 0.35, 0.10, 0.30, (200, 220, 220)),   # shower
        ],
        "living_room": [
            (0.35, 0.52, 0.28, 0.12, (120, 100, 80)),    # sofa
            (0.42, 0.33, 0.16, 0.10, (60, 60, 60)),       # TV
        ],
        "hallway": [
            (0.43, 0.32, 0.14, 0.36, (140, 120, 100)),   # door
        ],
        "dining_room": [
            (0.38, 0.45, 0.24, 0.14, (130, 110, 80)),    # table
            (0.42, 0.62, 0.08, 0.08, (100, 80, 60)),      # chair
        ],
    }

    for rx, ry, rw, rh, color in landmarks_spec.get(room_type, []):
        x1 = int(rx * width)
        y1 = int(ry * height)
        x2 = int((rx + rw) * width)
        y2 = int((ry + rh) * height)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(image, (x1, y1), (x2, y2), (200, 200, 200), 1)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("Nav VLA")
st.sidebar.markdown("**Language-Conditioned Indoor Navigation**")

instruction = st.sidebar.text_input(
    "Navigation Instruction",
    value="go to the kitchen",
    help="e.g. 'go to the kitchen', 'navigate near the fridge'",
)

room_types = ["living_room", "kitchen", "hallway", "bedroom", "bathroom"]
start_room = st.sidebar.selectbox("Start Room", room_types, index=0)

heading_deg = st.sidebar.slider(
    "Initial Heading (degrees)", min_value=0, max_value=360, value=0, step=15
)
initial_heading = math.radians(heading_deg)

generate_btn = st.sidebar.button("Generate Floor Plan")


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------

@st.cache_resource
def get_encoder() -> SceneEncoder:
    return SceneEncoder()


@st.cache_resource
def get_decoder() -> ActionDecoder:
    return ActionDecoder()


@st.cache_resource
def get_visualizer() -> NavVisualizer:
    return NavVisualizer(canvas_width=800, canvas_height=600)


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3 = st.tabs(["Scene Understanding", "Navigation Graph", "Full Pipeline"])


# -- Tab 1: Scene Understanding --
with tab1:
    st.header("Scene Understanding")

    col1, col2 = st.columns(2)

    with col1:
        selected_room = st.selectbox(
            "Select Room to Analyze",
            room_types,
            key="scene_room",
        )
        fpv_image = _generate_synthetic_fpv(selected_room)
        st.image(
            cv2.cvtColor(fpv_image, cv2.COLOR_BGR2RGB),
            caption=f"Synthetic FPV: {selected_room.replace('_', ' ').title()}",
            use_container_width=True,
        )

    with col2:
        encoder = get_encoder()
        context = encoder.encode(fpv_image)

        st.subheader("Classification Result")
        st.metric("Room Type", context.room_type.replace("_", " ").title())
        st.metric("Confidence", f"{context.confidence:.1%}")

        st.subheader("Detected Landmarks")
        if context.landmarks:
            for lm in context.landmarks:
                st.markdown(f"- **{lm}**")
        else:
            st.info("No landmarks detected")

        st.subheader("Scene Embedding")
        st.bar_chart(context.scene_embedding[:16])


# -- Tab 2: Navigation Graph --
with tab2:
    st.header("Navigation Graph")

    graph, room_rects = _create_sample_floor_plan()
    viz = get_visualizer()

    col1, col2 = st.columns([2, 1])

    with col1:
        floor_plan = viz.draw_floor_plan(graph)
        st.image(
            cv2.cvtColor(floor_plan, cv2.COLOR_BGR2RGB),
            caption="Apartment Floor Plan with Navigation Graph",
            use_container_width=True,
        )

    with col2:
        st.subheader("Graph Info")
        nodes = graph.get_nodes()
        edges = graph.get_edges()
        st.write(f"**Nodes:** {len(nodes)}")
        st.write(f"**Edges:** {len(edges) // 2} (bidirectional)")

        st.subheader("Rooms")
        for node in nodes:
            doorway_tag = " (doorway)" if node.is_doorway else ""
            lm_str = ", ".join(node.landmarks) if node.landmarks else "none"
            st.markdown(
                f"- **{node.room_type.replace('_', ' ').title()}**{doorway_tag}: "
                f"landmarks=[{lm_str}]"
            )

    # Pathfinding section
    st.subheader("Path Finding")
    pcol1, pcol2, pcol3 = st.columns(3)
    with pcol1:
        start_node = st.selectbox(
            "Start Node",
            [n.node_id for n in nodes],
            format_func=lambda nid: f"{nid}: {graph.get_node(nid).room_type}",
            key="pf_start",
        )
    with pcol2:
        goal_node = st.selectbox(
            "Goal Node",
            [n.node_id for n in nodes],
            format_func=lambda nid: f"{nid}: {graph.get_node(nid).room_type}",
            index=1,
            key="pf_goal",
        )
    with pcol3:
        find_path_btn = st.button("Find Path")

    if find_path_btn and start_node is not None and goal_node is not None:
        path = graph.find_path(start_node, goal_node)
        if path:
            st.success(f"Path found: {' -> '.join(str(p) for p in path)}")
            start_pos = graph.get_node(path[0]).position
            floor_plan_with_path = viz.draw_floor_plan(
                graph,
                highlight_path=path,
                robot_position=start_pos,
                robot_heading=0.0,
            )
            st.image(
                cv2.cvtColor(floor_plan_with_path, cv2.COLOR_BGR2RGB),
                caption="Floor Plan with Highlighted Path",
                use_container_width=True,
            )
        else:
            st.error("No path found between selected nodes.")


# -- Tab 3: Full Pipeline --
with tab3:
    st.header("Full Pipeline")
    st.markdown(
        f"**Instruction:** *{instruction}*  |  "
        f"**Start:** {start_room}  |  "
        f"**Heading:** {heading_deg} deg"
    )

    graph_full, _ = _create_sample_floor_plan()
    decoder = get_decoder()
    viz_full = get_visualizer()

    # Resolve goal
    try:
        goal_id = graph_full.resolve_goal(instruction)
        goal_node_obj = graph_full.get_node(goal_id)
        st.success(
            f"Goal resolved: Node {goal_id} — "
            f"{goal_node_obj.room_type.replace('_', ' ').title()}"
        )
    except ValueError as e:
        st.error(str(e))
        st.stop()

    # Find start node
    start_id: int | None = None
    for node in graph_full.get_nodes():
        if node.room_type == start_room:
            start_id = node.node_id
            break

    if start_id is None:
        st.error(f"Start room '{start_room}' not found in graph.")
        st.stop()

    # Plan path
    path = graph_full.find_path(start_id, goal_id)
    if not path:
        st.error("No path found!")
        st.stop()

    st.info(f"Path: {' -> '.join(str(p) for p in path)}")

    # Decode actions
    plan = decoder.decode(graph_full, path, current_heading=initial_heading)

    # Visualizations
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Floor Plan with Path")
        start_pos = graph_full.get_node(path[0]).position
        fp_img = viz_full.draw_floor_plan(
            graph_full,
            highlight_path=path,
            robot_position=start_pos,
            robot_heading=initial_heading,
        )
        st.image(
            cv2.cvtColor(fp_img, cv2.COLOR_BGR2RGB),
            use_container_width=True,
        )

    with col2:
        st.subheader("First-Person View")
        encoder_full = get_encoder()
        fpv = _generate_synthetic_fpv(start_room)
        context = encoder_full.encode(fpv)
        next_action = plan.actions[0] if plan.actions else None
        fpv_overlay = viz_full.draw_first_person_overlay(fpv, context, next_action)
        st.image(
            cv2.cvtColor(fpv_overlay, cv2.COLOR_BGR2RGB),
            use_container_width=True,
        )

    st.subheader("Action Sequence")
    action_img = viz_full.draw_action_sequence(plan)
    st.image(
        cv2.cvtColor(action_img, cv2.COLOR_BGR2RGB),
        use_container_width=True,
    )

    # Action details table
    st.subheader("Action Details")
    for i, action in enumerate(plan.actions):
        unit = "m" if action.action == "FORWARD" else "deg"
        if action.action == "STOP":
            unit = ""
        mag_str = f"{action.magnitude:.1f}{unit}" if unit else "-"
        st.markdown(
            f"**Step {i + 1}:** `{action.action}` | "
            f"Magnitude: {mag_str} | "
            f"*{action.expected_observation}*"
        )

    st.markdown("---")
    st.caption(
        f"Total distance: {plan.total_distance:.2f}m | "
        f"Steps: {plan.estimated_steps}"
    )
