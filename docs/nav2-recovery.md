# Discrete navigation recovery

Both text-only Sol and Qwen navigation use `v3.navigation.Motor`. Node arrival ends one movement command. Only the policy can issue STOP. The controller has no access to the annotation goal, reference route or simulator shortest paths.

## Source and scope

`cognitive_vln/semantic/nav2_recovery.py` translates the following components of [Navigation2 at 5cc04dc901fb](https://github.com/ros-navigation/navigation2/tree/5cc04dc901fb0316364ade345cdf77173500c641) to Python under [Apache 2.0](../cognitive_vln/pipeline/upstream_licenses/Navigation2.txt). The upstream C++ implementations, configurations and the [Nav2](https://arxiv.org/abs/2003.00368) and [Smac](https://arxiv.org/abs/2401.13078) papers inform the port.

| Upstream implementation | Behavior retained | Local adaptation |
| --- | --- | --- |
| [PositionGoalChecker](https://github.com/ros-navigation/navigation2/blob/5cc04dc901fb0316364ade345cdf77173500c641/nav2_controller/plugins/position_goal_checker.cpp) | Remaining path limit, position tolerance, optional hysteresis, state and reset | XZ ground plane with an additional XYZ distance gate. One checker per command. The motor remembers its last reached endpoint. |
| [RecoveryNode](https://github.com/ros-navigation/navigation2/blob/5cc04dc901fb0316364ade345cdf77173500c641/nav2_behavior_tree/plugins/control/recovery_node.cpp) | Primary action, recovery on failure, retry only after successful recovery | Synchronous children with one retry and distance reset disabled. Only a stall or lack of verified local steps qualifies. |
| [AStarAlgorithm](https://github.com/ros-navigation/navigation2/blob/5cc04dc901fb0316364ade345cdf77173500c641/nav2_smac_planner/include/nav2_smac_planner/a_star_impl.hpp) and [NodeLattice](https://github.com/ros-navigation/navigation2/blob/5cc04dc901fb0316364ade345cdf77173500c641/nav2_smac_planner/src/node_lattice.cpp) | Open queue, continuous poses with quantized graph keys, cost relaxation, visited set, primitive validation, bounded refinement within tolerance and parent backtrace | Habitat has 24 headings, 15° turns and a 25 cm forward step. A binary traversability check replaces graded costmap costs. Euclidean heuristic, half-cell graph resolution, unit turn cost and forward distance in lattice cells. At most 512 expansions with 8 on approach. |

The adapter omits ROS lifecycle and asynchronous behavior tree infrastructure, continuous analytic shortcuts, reverse driving, curves and path smoothing. Each returned action must be executable in Habitat. The [Habitat-Sim follower](https://github.com/facebookresearch/habitat-sim/blob/57ee4941dc4765240f0f91f70b2c97a919bf9038/src_python/habitat_sim/nav/greedy_geodesic_follower.py#L109-L111) supplies the default radius convention of 0.75 forward steps. Its privileged geodesic planner is excluded.

## Integration and safeguards

- A newly issued short destination inside the configured arrival radius uses the smaller of that radius and 0.75 steps. Reissuing an already reached destination preserves the configured radius. A new quarter-meter request can still execute a real step. The remaining path must be at most 1 m. The initial approach requires a clear segment except at coincident positions within 2 cm.
- Among actions already accepted by the map and live checks, prefer one safe at both the predicted support height and the current height when two mapped layers overlap. A fallback height bin with no observed navigable cell does not count.
- The ordinary tracker runs first. Recovery targets the next meter of the selected path, stopping at the endpoint for a shorter route. Recovery requires explicit links and a single support layer. Every translation is checked against the frozen links and current live observations, including a fresh check after turning.
- Return control to the tracker once a verified projection at least one step farther along the route is reached, or after verifying the rejoin target. No safe plan leaves the failure visible. All actions use the regular collision, observation and execution budgets.
- The decision log records `motor_recovery` with the trigger, target, planned action count and executed count. Recovery diagnostics stay out of the model input.

## Validation

Run `.sim/bin/python -m pytest -q tests/test_nav2_recovery.py tests/test_motor_tracking.py tests/test_sol_navigation.py tests/test_v3.py tests/test_stair_navigation.py tests/test_navigation_progress.py tests/test_waypoint_navigation.py tests/test_elevation_connectors.py`.

The Habitat comparison against `b653730` uses the same frozen map on both sides. It rebuilds each route from the measured pose after each saved node choice. Different poses can lead to different subsequent paths. The annotation goal is used only in the post-run scorer.

| Saved choices | Before | After |
| --- | --- | --- |
| Qwen, four unfinished sequences, 64 valid node requests | 20 arrived, 44 unverified | 64 arrived, including 49 without motion |
| Qwen simulator actions and collisions | 527 actions, 0 collisions | 294 actions, 0 collisions |
| Sol, 81 completed sequences | 76 successes, 173 node arrivals, 0 collisions | 76 successes, 173 node arrivals, 0 collisions |

Four empty Qwen replies were excluded from motor requests. None of the four Qwen sequences contained STOP. These are fixed-choice motor regressions. Measuring closed-loop policy success requires fresh model decisions.
