"""Topological navigation graph with Dijkstra path planning.

Represents an indoor environment as a graph of rooms/waypoints
connected by traversable edges. Supports language-conditioned
goal resolution and shortest-path planning.
"""

from __future__ import annotations

import heapq
import math
import re
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np


@dataclass
class NavNode:
    """A node in the navigation graph representing a room or waypoint."""

    node_id: int
    room_type: str
    position: tuple[float, float]
    landmarks: list[str] = field(default_factory=list)
    is_doorway: bool = False


@dataclass
class NavEdge:
    """A directed edge in the navigation graph."""

    from_id: int
    to_id: int
    distance: float
    heading: float  # radians, 0 = east, pi/2 = north


class NavigationGraph:
    """Topological graph for indoor navigation.

    Nodes represent rooms or waypoints; edges represent traversable
    connections with computed distance and heading.
    """

    # Room type synonyms for fuzzy matching in goal resolution.
    _ROOM_SYNONYMS: ClassVar[dict[str, list[str]]] = {
        "kitchen": ["kitchen", "cooking", "cook"],
        "bedroom": ["bedroom", "bed room", "sleeping"],
        "bathroom": ["bathroom", "bath room", "restroom", "toilet", "washroom"],
        "living_room": ["living room", "living_room", "lounge", "sitting room"],
        "hallway": ["hallway", "hall", "corridor", "passage"],
        "dining_room": ["dining room", "dining_room", "dining"],
    }

    def __init__(self) -> None:
        self._nodes: dict[int, NavNode] = {}
        self._edges: list[NavEdge] = []
        self._adjacency: dict[int, list[NavEdge]] = {}
        self._next_id: int = 0

    def add_node(
        self,
        room_type: str,
        position: tuple[float, float],
        landmarks: list[str] | None = None,
        is_doorway: bool = False,
    ) -> int:
        """Add a node to the graph and return its ID.

        Parameters
        ----------
        room_type : str
            Type of room (e.g., "kitchen", "bedroom").
        position : tuple[float, float]
            (x, y) position in world coordinates.
        landmarks : list[str] | None
            Notable objects at this location.
        is_doorway : bool
            Whether this node represents a doorway between rooms.

        Returns
        -------
        int
            The assigned node ID.
        """
        node_id = self._next_id
        self._next_id += 1
        node = NavNode(
            node_id=node_id,
            room_type=room_type,
            position=position,
            landmarks=landmarks or [],
            is_doorway=is_doorway,
        )
        self._nodes[node_id] = node
        self._adjacency[node_id] = []
        return node_id

    def add_edge(self, from_id: int, to_id: int) -> None:
        """Add a bidirectional edge between two nodes.

        Distance and heading are auto-computed from node positions.

        Parameters
        ----------
        from_id : int
            Source node ID.
        to_id : int
            Destination node ID.

        Raises
        ------
        KeyError
            If either node ID does not exist in the graph.
        """
        if from_id not in self._nodes:
            raise KeyError(f"Node {from_id} not found in graph")
        if to_id not in self._nodes:
            raise KeyError(f"Node {to_id} not found in graph")

        p1 = self._nodes[from_id].position
        p2 = self._nodes[to_id].position

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        distance = math.hypot(dx, dy)
        heading_fwd = math.atan2(dy, dx)
        heading_rev = math.atan2(-dy, -dx)

        edge_fwd = NavEdge(
            from_id=from_id,
            to_id=to_id,
            distance=distance,
            heading=heading_fwd,
        )
        edge_rev = NavEdge(
            from_id=to_id,
            to_id=from_id,
            distance=distance,
            heading=heading_rev,
        )

        self._edges.append(edge_fwd)
        self._edges.append(edge_rev)
        self._adjacency[from_id].append(edge_fwd)
        self._adjacency[to_id].append(edge_rev)

    def find_path(self, start_id: int, goal_id: int) -> list[int]:
        """Find shortest path using Dijkstra's algorithm.

        Parameters
        ----------
        start_id : int
            Starting node ID.
        goal_id : int
            Goal node ID.

        Returns
        -------
        list[int]
            Ordered list of node IDs from start to goal (inclusive).
            Empty list if no path exists.

        Raises
        ------
        KeyError
            If start or goal node does not exist.
        """
        if start_id not in self._nodes:
            raise KeyError(f"Start node {start_id} not found")
        if goal_id not in self._nodes:
            raise KeyError(f"Goal node {goal_id} not found")

        if start_id == goal_id:
            return [start_id]

        # Dijkstra's algorithm
        dist: dict[int, float] = {nid: float("inf") for nid in self._nodes}
        prev: dict[int, int | None] = {nid: None for nid in self._nodes}
        dist[start_id] = 0.0

        # Priority queue: (distance, node_id)
        pq: list[tuple[float, int]] = [(0.0, start_id)]
        visited: set[int] = set()

        while pq:
            d, u = heapq.heappop(pq)
            if u in visited:
                continue
            visited.add(u)

            if u == goal_id:
                break

            for edge in self._adjacency.get(u, []):
                v = edge.to_id
                if v in visited:
                    continue
                new_dist = d + edge.distance
                if new_dist < dist[v]:
                    dist[v] = new_dist
                    prev[v] = u
                    heapq.heappush(pq, (new_dist, v))

        # Reconstruct path
        if dist[goal_id] == float("inf"):
            return []

        path: list[int] = []
        current: int | None = goal_id
        while current is not None:
            path.append(current)
            current = prev[current]
        path.reverse()
        return path

    def resolve_goal(self, instruction: str) -> int:
        """Resolve a natural language instruction to a goal node ID.

        Supports instructions like:
        - "go to the kitchen"
        - "navigate to the bedroom"
        - "go near the fridge"

        Parameters
        ----------
        instruction : str
            Natural language navigation instruction.

        Returns
        -------
        int
            The node ID that best matches the instruction.

        Raises
        ------
        ValueError
            If no matching node is found.
        """
        text = instruction.lower().strip()

        # Try landmark matching first ("go near the fridge")
        landmark_match = self._match_landmark(text)
        if landmark_match is not None:
            return landmark_match

        # Try room type matching ("go to the kitchen")
        room_match = self._match_room_type(text)
        if room_match is not None:
            return room_match

        raise ValueError(
            f"Could not resolve goal from instruction: '{instruction}'"
        )

    def _match_room_type(self, text: str) -> int | None:
        """Match instruction text to a room type node."""
        for room_type, synonyms in self._ROOM_SYNONYMS.items():
            for synonym in synonyms:
                if synonym in text:
                    # Find first non-doorway node of this room type
                    for node in self._nodes.values():
                        if node.room_type == room_type and not node.is_doorway:
                            return node.node_id
                    # Fall back to any node of this type
                    for node in self._nodes.values():
                        if node.room_type == room_type:
                            return node.node_id
        return None

    def _match_landmark(self, text: str) -> int | None:
        """Match instruction text to a node with a specific landmark."""
        # Extract landmark keywords from the instruction
        # Pattern: "near the X", "by the X", "at the X", "to the X"
        patterns = [
            r"near (?:the )?(\w+)",
            r"by (?:the )?(\w+)",
            r"at (?:the )?(\w+)",
            r"next to (?:the )?(\w+)",
        ]

        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                target = match.group(1).lower()
                for node in self._nodes.values():
                    for landmark in node.landmarks:
                        if target in landmark.lower() or landmark.lower() in target:
                            return node.node_id
        return None

    @classmethod
    def from_floor_plan(
        cls,
        rooms: list[dict[str, object]],
        connections: list[tuple[int, int]],
    ) -> NavigationGraph:
        """Build a navigation graph from room definitions.

        Parameters
        ----------
        rooms : list[dict]
            Each dict must have keys: "room_type", "position" (x, y tuple).
            Optional keys: "landmarks" (list[str]), "is_doorway" (bool).
        connections : list[tuple[int, int]]
            Pairs of room indices (0-based) to connect.

        Returns
        -------
        NavigationGraph
            A fully constructed navigation graph.
        """
        graph = cls()
        id_map: dict[int, int] = {}

        for idx, room in enumerate(rooms):
            node_id = graph.add_node(
                room_type=str(room["room_type"]),
                position=room["position"],  # type: ignore[arg-type]
                landmarks=room.get("landmarks", []),  # type: ignore[arg-type]
                is_doorway=bool(room.get("is_doorway", False)),
            )
            id_map[idx] = node_id

        for from_idx, to_idx in connections:
            graph.add_edge(id_map[from_idx], id_map[to_idx])

        return graph

    def get_nodes(self) -> list[NavNode]:
        """Return all nodes in the graph."""
        return list(self._nodes.values())

    def get_edges(self) -> list[NavEdge]:
        """Return all edges in the graph."""
        return list(self._edges)

    def get_node(self, node_id: int) -> NavNode:
        """Return a specific node by ID.

        Raises
        ------
        KeyError
            If the node ID does not exist.
        """
        if node_id not in self._nodes:
            raise KeyError(f"Node {node_id} not found")
        return self._nodes[node_id]
