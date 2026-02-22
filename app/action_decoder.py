"""Action decoder for converting navigation paths into discrete actions.

Translates a sequence of graph node IDs into a series of
FORWARD / TURN_LEFT / TURN_RIGHT / STOP actions with magnitudes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from app.nav_graph import NavigationGraph


class Action(str, Enum):
    """Discrete navigation actions."""

    FORWARD = "FORWARD"
    TURN_LEFT = "TURN_LEFT"
    TURN_RIGHT = "TURN_RIGHT"
    STOP = "STOP"


@dataclass
class NavigationAction:
    """A single navigation action with magnitude and expected observation."""

    action: str
    magnitude: float  # meters for FORWARD, degrees for TURN
    expected_observation: str  # e.g. "you should see the kitchen ahead"


@dataclass
class NavigationPlan:
    """A complete plan of navigation actions."""

    actions: list[NavigationAction]
    total_distance: float
    estimated_steps: int
    path_node_ids: list[int]


class ActionDecoder:
    """Decodes navigation graph paths into discrete action sequences.

    For each consecutive pair of nodes in a path, computes the
    required heading change and emits turn/forward actions.
    """

    def decode(
        self,
        graph: NavigationGraph,
        path: list[int],
        current_heading: float = 0.0,
    ) -> NavigationPlan:
        """Decode a path into a navigation plan.

        Parameters
        ----------
        graph : NavigationGraph
            The navigation graph containing node positions.
        path : list[int]
            Ordered list of node IDs to traverse.
        current_heading : float
            Initial heading in radians (0 = east, pi/2 = north).

        Returns
        -------
        NavigationPlan
            Complete action plan with all navigation actions.
        """
        if not path:
            return NavigationPlan(
                actions=[NavigationAction(
                    action=Action.STOP.value,
                    magnitude=0.0,
                    expected_observation="no path to follow",
                )],
                total_distance=0.0,
                estimated_steps=1,
                path_node_ids=[],
            )

        if len(path) == 1:
            node = graph.get_node(path[0])
            return NavigationPlan(
                actions=[NavigationAction(
                    action=Action.STOP.value,
                    magnitude=0.0,
                    expected_observation=f"you are already at the {node.room_type}",
                )],
                total_distance=0.0,
                estimated_steps=1,
                path_node_ids=path,
            )

        actions: list[NavigationAction] = []
        total_distance = 0.0
        heading = current_heading

        for i in range(len(path) - 1):
            current_node = graph.get_node(path[i])
            next_node = graph.get_node(path[i + 1])

            # Compute target heading
            dx = next_node.position[0] - current_node.position[0]
            dy = next_node.position[1] - current_node.position[1]
            target_heading = math.atan2(dy, dx)
            distance = math.hypot(dx, dy)

            # Emit turn action if needed
            turn_action, turn_degrees = self.get_heading_change(
                heading, target_heading
            )
            if turn_degrees > 2.0:  # Skip tiny adjustments
                landmark_hint = ""
                if next_node.landmarks:
                    landmark_hint = f" toward the {next_node.landmarks[0]}"
                actions.append(NavigationAction(
                    action=turn_action,
                    magnitude=round(turn_degrees, 1),
                    expected_observation=(
                        f"turn to face the {next_node.room_type}{landmark_hint}"
                    ),
                ))

            # Emit forward action
            landmarks_str = ""
            if next_node.landmarks:
                landmarks_str = f" with {', '.join(next_node.landmarks)}"
            actions.append(NavigationAction(
                action=Action.FORWARD.value,
                magnitude=round(distance, 2),
                expected_observation=(
                    f"you should see the {next_node.room_type} ahead{landmarks_str}"
                ),
            ))

            heading = target_heading
            total_distance += distance

        # Final STOP action
        final_node = graph.get_node(path[-1])
        landmarks_desc = ""
        if final_node.landmarks:
            landmarks_desc = f" with {', '.join(final_node.landmarks)}"
        actions.append(NavigationAction(
            action=Action.STOP.value,
            magnitude=0.0,
            expected_observation=(
                f"you have arrived at the {final_node.room_type}{landmarks_desc}"
            ),
        ))

        return NavigationPlan(
            actions=actions,
            total_distance=round(total_distance, 2),
            estimated_steps=len(actions),
            path_node_ids=path,
        )

    @staticmethod
    def get_heading_change(
        current: float, target: float
    ) -> tuple[str, float]:
        """Compute the required turn action and magnitude.

        Parameters
        ----------
        current : float
            Current heading in radians.
        target : float
            Target heading in radians.

        Returns
        -------
        tuple[str, float]
            (action_name, degrees) where action is TURN_LEFT or TURN_RIGHT
            and degrees is always positive.
        """
        diff = target - current
        # Normalize to [-pi, pi]
        diff = math.atan2(math.sin(diff), math.cos(diff))
        degrees = abs(math.degrees(diff))

        if diff >= 0:
            # Positive angle → counter-clockwise → TURN_LEFT
            return Action.TURN_LEFT.value, round(degrees, 1)
        else:
            return Action.TURN_RIGHT.value, round(degrees, 1)
