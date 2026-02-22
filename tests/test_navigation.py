"""Tests for the Nav VLA navigation pipeline.

Covers navigation graph construction, Dijkstra pathfinding,
goal resolution, action decoding, and scene encoding.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from app.action_decoder import Action, ActionDecoder, NavigationAction, NavigationPlan
from app.nav_graph import NavigationGraph, NavNode, NavEdge
from app.scene_encoder import SceneEncoder, SceneContext


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_graph() -> NavigationGraph:
    """Build a simple 4-node graph for testing.

    Layout (positions):
        0: living_room (0, 0)
        1: hallway     (3, 0)   -- doorway
        2: kitchen     (6, 0)
        3: bedroom     (3, 4)

    Edges: 0-1, 1-2, 1-3
    """
    graph = NavigationGraph()
    graph.add_node("living_room", (0.0, 0.0), landmarks=["sofa", "TV"])
    graph.add_node("hallway", (3.0, 0.0), landmarks=["door"], is_doorway=True)
    graph.add_node("kitchen", (6.0, 0.0), landmarks=["fridge", "stove"])
    graph.add_node("bedroom", (3.0, 4.0), landmarks=["bed", "wardrobe"])

    graph.add_edge(0, 1)
    graph.add_edge(1, 2)
    graph.add_edge(1, 3)

    return graph


@pytest.fixture
def encoder() -> SceneEncoder:
    return SceneEncoder()


@pytest.fixture
def decoder() -> ActionDecoder:
    return ActionDecoder()


# ---------------------------------------------------------------------------
# TestNavigationGraph
# ---------------------------------------------------------------------------

class TestNavigationGraph:
    """Tests for NavigationGraph construction and pathfinding."""

    def test_add_node_returns_sequential_ids(self) -> None:
        graph = NavigationGraph()
        id0 = graph.add_node("kitchen", (0.0, 0.0))
        id1 = graph.add_node("bedroom", (1.0, 0.0))
        id2 = graph.add_node("hallway", (2.0, 0.0))

        assert id0 == 0
        assert id1 == 1
        assert id2 == 2

    def test_add_node_stores_properties(self) -> None:
        graph = NavigationGraph()
        nid = graph.add_node(
            "kitchen", (5.0, 3.0), landmarks=["fridge"], is_doorway=False
        )
        node = graph.get_node(nid)

        assert node.room_type == "kitchen"
        assert node.position == (5.0, 3.0)
        assert node.landmarks == ["fridge"]
        assert node.is_doorway is False

    def test_add_edge_computes_distance(self, sample_graph: NavigationGraph) -> None:
        edges = sample_graph.get_edges()
        # Edge from node 0 (0,0) to node 1 (3,0): distance = 3.0
        edge_01 = [e for e in edges if e.from_id == 0 and e.to_id == 1]
        assert len(edge_01) == 1
        assert abs(edge_01[0].distance - 3.0) < 1e-6

    def test_add_edge_computes_heading(self, sample_graph: NavigationGraph) -> None:
        edges = sample_graph.get_edges()
        # From node 0 (0,0) to node 1 (3,0): heading east = 0 radians
        edge_01 = [e for e in edges if e.from_id == 0 and e.to_id == 1]
        assert abs(edge_01[0].heading - 0.0) < 1e-6

        # From node 1 (3,0) to node 3 (3,4): heading = pi/2 (north in math coords)
        edge_13 = [e for e in edges if e.from_id == 1 and e.to_id == 3]
        assert len(edge_13) == 1
        assert abs(edge_13[0].heading - math.pi / 2) < 1e-6

    def test_add_edge_bidirectional(self, sample_graph: NavigationGraph) -> None:
        edges = sample_graph.get_edges()
        fwd = [e for e in edges if e.from_id == 0 and e.to_id == 1]
        rev = [e for e in edges if e.from_id == 1 and e.to_id == 0]
        assert len(fwd) == 1
        assert len(rev) == 1
        assert abs(fwd[0].distance - rev[0].distance) < 1e-6

    def test_add_edge_invalid_node_raises(self) -> None:
        graph = NavigationGraph()
        graph.add_node("kitchen", (0.0, 0.0))

        with pytest.raises(KeyError):
            graph.add_edge(0, 99)

    def test_dijkstra_direct_path(self, sample_graph: NavigationGraph) -> None:
        path = sample_graph.find_path(0, 1)
        assert path == [0, 1]

    def test_dijkstra_multi_hop(self, sample_graph: NavigationGraph) -> None:
        # 0 -> 2 must go through 1
        path = sample_graph.find_path(0, 2)
        assert path == [0, 1, 2]

    def test_dijkstra_shortest_path(self, sample_graph: NavigationGraph) -> None:
        # 0 -> 3 must go through 1 (no direct edge)
        path = sample_graph.find_path(0, 3)
        assert path == [0, 1, 3]

    def test_dijkstra_same_node(self, sample_graph: NavigationGraph) -> None:
        path = sample_graph.find_path(0, 0)
        assert path == [0]

    def test_dijkstra_no_path(self) -> None:
        graph = NavigationGraph()
        graph.add_node("kitchen", (0.0, 0.0))
        graph.add_node("bedroom", (5.0, 5.0))
        # No edge between them

        path = graph.find_path(0, 1)
        assert path == []

    def test_dijkstra_invalid_node_raises(self, sample_graph: NavigationGraph) -> None:
        with pytest.raises(KeyError):
            sample_graph.find_path(0, 99)

    def test_resolve_goal_room_type(self, sample_graph: NavigationGraph) -> None:
        goal = sample_graph.resolve_goal("go to the kitchen")
        node = sample_graph.get_node(goal)
        assert node.room_type == "kitchen"

    def test_resolve_goal_navigate(self, sample_graph: NavigationGraph) -> None:
        goal = sample_graph.resolve_goal("navigate to the bedroom")
        node = sample_graph.get_node(goal)
        assert node.room_type == "bedroom"

    def test_resolve_goal_landmark(self, sample_graph: NavigationGraph) -> None:
        goal = sample_graph.resolve_goal("go near the fridge")
        node = sample_graph.get_node(goal)
        assert "fridge" in node.landmarks

    def test_resolve_goal_no_match_raises(self, sample_graph: NavigationGraph) -> None:
        with pytest.raises(ValueError):
            sample_graph.resolve_goal("teleport to mars")

    def test_resolve_goal_synonym(self, sample_graph: NavigationGraph) -> None:
        # "lounge" should match "living_room"
        goal = sample_graph.resolve_goal("go to the lounge")
        node = sample_graph.get_node(goal)
        assert node.room_type == "living_room"

    def test_from_floor_plan(self) -> None:
        rooms = [
            {"room_type": "kitchen", "position": (0.0, 0.0), "landmarks": ["fridge"]},
            {"room_type": "bedroom", "position": (3.0, 0.0), "landmarks": ["bed"]},
        ]
        connections = [(0, 1)]

        graph = NavigationGraph.from_floor_plan(rooms, connections)
        nodes = graph.get_nodes()

        assert len(nodes) == 2
        assert nodes[0].room_type == "kitchen"
        assert nodes[1].room_type == "bedroom"

        path = graph.find_path(0, 1)
        assert path == [0, 1]

    def test_get_nodes_and_edges(self, sample_graph: NavigationGraph) -> None:
        nodes = sample_graph.get_nodes()
        edges = sample_graph.get_edges()

        assert len(nodes) == 4
        # 3 edges * 2 (bidirectional) = 6
        assert len(edges) == 6


# ---------------------------------------------------------------------------
# TestActionDecoder
# ---------------------------------------------------------------------------

class TestActionDecoder:
    """Tests for ActionDecoder action generation."""

    def test_empty_path(self, decoder: ActionDecoder, sample_graph: NavigationGraph) -> None:
        plan = decoder.decode(sample_graph, [])
        assert len(plan.actions) == 1
        assert plan.actions[0].action == Action.STOP.value
        assert plan.total_distance == 0.0

    def test_single_node_path(
        self, decoder: ActionDecoder, sample_graph: NavigationGraph
    ) -> None:
        plan = decoder.decode(sample_graph, [0])
        assert len(plan.actions) == 1
        assert plan.actions[0].action == Action.STOP.value
        assert "already" in plan.actions[0].expected_observation

    def test_action_sequence_ends_with_stop(
        self, decoder: ActionDecoder, sample_graph: NavigationGraph
    ) -> None:
        path = sample_graph.find_path(0, 2)
        plan = decoder.decode(sample_graph, path)

        assert plan.actions[-1].action == Action.STOP.value

    def test_forward_action_distance(
        self, decoder: ActionDecoder, sample_graph: NavigationGraph
    ) -> None:
        # Path 0 -> 1: straight east, distance = 3.0
        plan = decoder.decode(sample_graph, [0, 1], current_heading=0.0)

        forward_actions = [a for a in plan.actions if a.action == Action.FORWARD.value]
        assert len(forward_actions) == 1
        assert abs(forward_actions[0].magnitude - 3.0) < 0.1

    def test_total_distance(
        self, decoder: ActionDecoder, sample_graph: NavigationGraph
    ) -> None:
        path = sample_graph.find_path(0, 2)  # [0, 1, 2]
        plan = decoder.decode(sample_graph, path)

        # 0->1 = 3.0, 1->2 = 3.0; total = 6.0
        assert abs(plan.total_distance - 6.0) < 0.1

    def test_turn_action_emitted(
        self, decoder: ActionDecoder, sample_graph: NavigationGraph
    ) -> None:
        # Path 0 -> 1 -> 3: east then north => 90 degree left turn at node 1
        path = [0, 1, 3]
        plan = decoder.decode(sample_graph, path, current_heading=0.0)

        turn_actions = [
            a for a in plan.actions
            if a.action in (Action.TURN_LEFT.value, Action.TURN_RIGHT.value)
        ]
        assert len(turn_actions) >= 1
        # Should be a ~90 degree turn
        assert abs(turn_actions[0].magnitude - 90.0) < 5.0

    def test_heading_change_left(self, decoder: ActionDecoder) -> None:
        action, degrees = decoder.get_heading_change(0.0, math.pi / 2)
        assert action == Action.TURN_LEFT.value
        assert abs(degrees - 90.0) < 1.0

    def test_heading_change_right(self, decoder: ActionDecoder) -> None:
        action, degrees = decoder.get_heading_change(0.0, -math.pi / 2)
        assert action == Action.TURN_RIGHT.value
        assert abs(degrees - 90.0) < 1.0

    def test_heading_change_180(self, decoder: ActionDecoder) -> None:
        _, degrees = decoder.get_heading_change(0.0, math.pi)
        assert abs(degrees - 180.0) < 1.0

    def test_heading_change_zero(self, decoder: ActionDecoder) -> None:
        _, degrees = decoder.get_heading_change(0.0, 0.0)
        assert degrees < 1.0

    def test_plan_has_expected_observations(
        self, decoder: ActionDecoder, sample_graph: NavigationGraph
    ) -> None:
        path = sample_graph.find_path(0, 2)
        plan = decoder.decode(sample_graph, path)

        for action in plan.actions:
            assert isinstance(action.expected_observation, str)
            assert len(action.expected_observation) > 0

    def test_plan_path_node_ids(
        self, decoder: ActionDecoder, sample_graph: NavigationGraph
    ) -> None:
        path = [0, 1, 2]
        plan = decoder.decode(sample_graph, path)
        assert plan.path_node_ids == [0, 1, 2]


# ---------------------------------------------------------------------------
# TestSceneEncoder
# ---------------------------------------------------------------------------

class TestSceneEncoder:
    """Tests for SceneEncoder room classification and landmark detection."""

    @staticmethod
    def _make_colored_image(
        bgr: tuple[int, int, int], width: int = 200, height: int = 150
    ) -> np.ndarray:
        """Create a solid-colored test image."""
        return np.full((height, width, 3), bgr, dtype=np.uint8)

    @staticmethod
    def _make_room_image_with_rectangles(
        bgr: tuple[int, int, int], width: int = 200, height: int = 150
    ) -> np.ndarray:
        """Create a colored image with rectangular shapes for landmark detection."""
        img = np.full((height, width, 3), bgr, dtype=np.uint8)

        # Add a tall rectangle (potential door/fridge)
        cv2.rectangle(img, (20, 10), (50, 100), (200, 200, 200), 2)

        # Add a wide rectangle (potential table/bed)
        cv2.rectangle(img, (80, 80), (180, 120), (150, 150, 150), 2)

        return img

    def test_encode_returns_scene_context(self, encoder: SceneEncoder) -> None:
        img = self._make_colored_image((80, 180, 80))  # green => kitchen
        context = encoder.encode(img)

        assert isinstance(context, SceneContext)
        assert isinstance(context.room_type, str)
        assert 0.0 <= context.confidence <= 1.0
        assert isinstance(context.landmarks, list)
        assert context.scene_embedding.shape == (64,)

    def test_classify_green_as_kitchen(self, encoder: SceneEncoder) -> None:
        img = self._make_colored_image((80, 180, 80))  # BGR green
        context = encoder.encode(img)
        assert context.room_type == "kitchen"

    def test_classify_blue_as_bedroom(self, encoder: SceneEncoder) -> None:
        img = self._make_colored_image((180, 120, 60))  # BGR blue
        context = encoder.encode(img)
        assert context.room_type == "bedroom"

    def test_classify_cyan_as_bathroom(self, encoder: SceneEncoder) -> None:
        img = self._make_colored_image((180, 180, 60))  # BGR cyan
        context = encoder.encode(img)
        assert context.room_type == "bathroom"

    def test_classify_gray_as_hallway(self, encoder: SceneEncoder) -> None:
        img = self._make_colored_image((128, 128, 128))  # gray
        context = encoder.encode(img)
        assert context.room_type == "hallway"

    def test_embedding_is_normalized(self, encoder: SceneEncoder) -> None:
        img = self._make_colored_image((100, 150, 200))
        context = encoder.encode(img)
        norm = np.linalg.norm(context.scene_embedding)
        assert abs(norm - 1.0) < 0.01

    def test_embedding_dimension(self, encoder: SceneEncoder) -> None:
        img = self._make_colored_image((100, 150, 200))
        context = encoder.encode(img)
        assert context.scene_embedding.shape == (64,)

    def test_landmark_detection_with_rectangles(self, encoder: SceneEncoder) -> None:
        img = self._make_room_image_with_rectangles((80, 180, 80))
        context = encoder.encode(img)
        # Should detect at least one landmark from the drawn rectangles
        assert len(context.landmarks) >= 1

    def test_empty_image(self, encoder: SceneEncoder) -> None:
        context = encoder.encode(np.array([], dtype=np.uint8))
        assert context.room_type == "hallway"
        assert context.confidence == 0.0

    def test_spatial_layout_has_image_size(self, encoder: SceneEncoder) -> None:
        img = self._make_colored_image((100, 150, 200))
        context = encoder.encode(img)
        assert "image_size" in context.spatial_layout

    def test_different_rooms_different_embeddings(self, encoder: SceneEncoder) -> None:
        img_green = self._make_colored_image((80, 180, 80))
        img_blue = self._make_colored_image((180, 120, 60))

        ctx_green = encoder.encode(img_green)
        ctx_blue = encoder.encode(img_blue)

        cosine_sim = np.dot(ctx_green.scene_embedding, ctx_blue.scene_embedding)
        # Different room images should have different embeddings
        assert cosine_sim < 0.99
