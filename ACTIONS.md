# Policy actions

Choose the action at each decision. The same episode can mix all the actions
below, including when a saved run carries an older action profile.

| Policy return value | Meaning |
| --- | --- |
| `B.forward(0.50)` | Walk 50 cm forward. |
| `B.backward(0.25)` | Walk 25 cm backward while facing the initial heading. The default is 25 cm. |
| `B.turn(30)` | Turn left by 30°. Negative angles turn right. Use the recorded angles in `client.contracts()`. |
| `B.head_pitch(-10)` | Set absolute neck pitch. G1+ supports −36° to +25°. Zero restores neutral pitch. |
| `B.path([[0.25, 0, 0], [0.50, 0.10, 0]])` | Track a path from the observation pose. |
| `B.path([[-0.50, 0, 0]], reverse=True)` | Back up along a path behind the robot. |
| `[B.backward(), B.turn(30)]` | Execute both actions in order under one decision. |
| `"STOP"` | Finish the episode for scoring. |

Import `BenchmarkClient` from `xvinavbench_client` as `B`. Supply positive
distances in metres for both straight moves. Forward and backward share
path tracking and deceleration. The travel direction determines which way
to settle the feet. A completed move can have residual motion. Stability
diagnostics do not gate the next action.

## Paths and decisions

Use `[x, y, yaw]` points relative to the observation, with x forward, y left
and yaw in radians. Bounded actions follow at most 1 m of source path per
decision. When alignment requires more than 45°, the default is to turn and
return a new observation for replanning. Use
`follow_original_path_after_turn=True` to continue along the same path after
alignment. Set `reverse=True` for reverse tracking and supply the points in
the direction of travel.

Return a single action or a list of 1–9 primitives and single-point paths.
A trailing `"STOP"` counts toward the nine entries. Return a multi-point
path on its own. Example:

```python
from xvinavbench_client import BenchmarkClient as B

def act(observation):
    return [B.head_pitch(0), B.backward(0.25), B.turn(30)]
```

The service accepts primitive and path commands. It keeps the locomotion
planner internal and treats joint positions as observations. A low-level
session ends with `session.finish("model_stop")`. Cancelling a move leaves
the episode open.

## RandomPolicy

A complete round produces nine decisions. The policy shuffles four pairs
of decisions. Each pair combines opposite turns or short outward and return
moves to limit drift. The last decision restores neutral neck pitch and
requests a short single-point path. Distance, angle and order vary by seed.
The return moves use the current observation frame. Actual displacement depends
on tracking error and obstacles.

| Decisions per round | Commands |
| --- | --- |
| 2 | Pitch up, turn and advance in one group. Pitch down, back up and turn the opposite way in another. |
| 2 | Follow a forward or reverse path directly. |
| 2 | Align to a forward or reverse path, then return a new observation to the policy. |
| 2 | Align to a forward or reverse path, then follow the original path. |
| 1 | Restore neutral pitch and follow a single-point path. |

A round requests 14 individual actions. The default policy sends `STOP` on
the next observation. Use `--max-steps 18` for two rounds or a smaller positive
limit for a partial run. A failed move skips the rest of its group. A fall or
another terminal event can end the episode before every action executes.
The example samples actions without using the instruction to navigate.

```bash
python policy.py --mode local --home ./XVI-Home10 --episode 1 --seed 42 --out ./runs/example
```

Set `XVI_RANDOM_SEED` and `XVI_MAX_STEPS` when loading `policy.py:create`
directly through the server. With a seed, the episode ID determines the
random sequence across workers and restarts. For policies operating on a
live action ID, `session.update_action(...)` and `session.cancel_action(...)`
manage that action separately from the decisions returned by `act()`.
