# Copyright (c) 2025 Prabhav Saxena
# Copyright (c) 2019 Intel Corporation
# Copyright (c) 2020, 2021 Samsung Research America
# Copyright (c) 2020 Applied Electric Vehicles Pty Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Python ports from ros-navigation/navigation2 at 5cc04dc901fb.

Source paths and local changes are documented in docs/nav2-recovery.md.
The simulator is synchronous, uses XZ on the ground and has only three
motion primitives. No ROS services, pose setters or simulator path queries.
"""
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from math import dist, inf

from ..habitat import MOVES, heading_vector
from ..pipeline.planning import yaw_from_forward


class PositionGoalChecker:
    """nav2_controller/plugins/position_goal_checker.cpp, position only."""

    def __init__(self, tolerance=.25, *, buffer=0., path_tolerance=1., stateful=True):
        self.tolerance_sq = tolerance**2
        self.buffer = buffer
        self.reset_sq = (tolerance + buffer)**2
        self.path_tolerance = path_tolerance
        self.stateful = stateful
        self.reset()

    def reset(self):
        self.reached = False

    def is_goal_reached(self, pose, goal, path_length):
        if path_length > self.path_tolerance:
            return False
        square = (pose[0]-goal[0])**2 + (pose[2]-goal[2])**2
        if self.stateful and self.reached:
            if self.buffer > 0 and square > self.reset_sq:
                self.reset()
                return False
            return True
        reached = square <= self.tolerance_sq
        if self.stateful and reached:
            self.reached = True
        return reached


def recover(primary, recovery, *, retries=1):
    """RecoveryNode::tick with blocking children and reset_distance=0.

    Only local tracking failures enter the recovery branch. A skipped or
    failed recovery returns immediately. A successful recovery (None)
    retries the primary child, which alone can declare arrival.
    """
    result = primary()
    for _ in range(retries):
        if result not in ("local_unverified", "route_stalled"):
            break
        status = recovery(result)
        if status is not None:
            return status
        result = primary()
    return result


@dataclass(frozen=True)
class Node:
    point: tuple
    heading: int
    cost: float = 0.
    parent: "Node" = None
    action: str = ""


def backtrace(node):
    """NodeLattice::backtracePath in execution order, without the start."""
    path = []
    while node.parent is not None:
        path.append(node.action)
        node = node.parent
    return path[::-1]


def forward_endpoint(floor, point, offset):
    """Predict the endpoint height for validation only, never set the pose."""
    dest = (offset + point).tolist()
    cell = floor.index(dest)
    if not floor.contains(cell):
        return None
    dest[1] = floor.xyz(cell)[1]
    return tuple(dest)


class SmacLattice:
    """Local specialization of Nav2's AStarAlgorithm<NodeLattice>.

    Keep continuous primitive endpoints on the heap. Only the graph key is
    quantized. Rotate in place or drive straight on one verified floor.
    """
    def __init__(self, floor, forward, valid):
        self.floor = floor
        self.valid = valid
        self.resolution = floor.cell / 2
        turn = MOVES["turn_left"]
        yaw = yaw_from_forward(forward)
        self.offsets = [heading_vector(yaw + i*turn) * MOVES["move_forward"]
                        for i in range(round(360/turn))]

    def index(self, node):
        x, _, z = node.point
        return round(x/self.resolution), round(z/self.resolution), node.heading

    def neighbors(self, node, visited):
        # NodeLattice::getNeighbors / getTraversalCost. Binary costmap,
        # no curved or reverse primitives. Costs are in lattice cells.
        for delta, action in ((1, "turn_left"), (-1, "turn_right")):
            heading = (node.heading + delta) % len(self.offsets)
            turn = Node(node.point, heading, node.cost+1., node, action)
            if self.index(turn) not in visited:
                yield turn
        dest = forward_endpoint(self.floor, node.point, self.offsets[node.heading])
        if dest is not None and self.valid(node.point, dest):
            child = Node(dest, node.heading, node.cost + MOVES["move_forward"]/self.resolution,
                         node, "move_forward")
            if self.index(child) not in visited:
                yield child

    def create_path(self, start, goal, tolerance, *, max_iterations=512, on_approach=8):
        """AStarAlgorithm::createPath with a finite expansion budget.

        No continuous analytic shortcut is executable. Use the Euclidean
        lower bound and accept a tolerance goal only with a clear rejoin.
        """
        goal = tuple(goal)
        root = Node(tuple(start), 0)
        sequence = count()
        queue = [(0., next(sequence), root)]
        costs = {self.index(root): 0.}
        visited = set()
        closest, best = inf, None
        approach = 0
        while queue and len(visited) < max_iterations:
            _, _, node = heappop(queue)
            key = self.index(node)
            if key in visited or node.cost > costs[key]:
                continue
            visited.add(key)
            if node.point == goal:
                return backtrace(node)
            if best is not None:
                approach += 1
                if approach >= on_approach:
                    break
            for child in self.neighbors(node, visited):
                index = self.index(child)
                if child.cost >= costs.get(index, inf):
                    continue
                costs[index] = child.cost
                gap = dist(child.point, goal)
                if (child.action == "move_forward" and gap < min(tolerance, closest)
                        and self.valid(child.point, goal)):
                    closest, best = gap, child
                heappush(queue, (child.cost + gap/self.resolution, next(sequence), child))
        return backtrace(best) if best is not None else []


class DecisionProgressChecker:
    """Nav2 SimpleProgressChecker adapted to synchronous failed movement commands.

    nav2_controller/plugins/simple_progress_checker.cpp uses a baseline pose
    and a time allowance. Sample XYZ once per failed command and use the
    configured repeat limit as the clock, independent of inference speed.
    """

    def __init__(self, start, allowance, radius=.5):
        self.radius = radius
        self.allowance = allowance
        self.baseline = tuple(start)
        self.count = 0

    def check(self, position):
        if dist(self.baseline, position) > self.radius:
            self.baseline = tuple(position)
            self.count = 0
        else:
            self.count += 1
        return self.count < self.allowance
