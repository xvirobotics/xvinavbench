"""Run from the SDK root with python -m unittest discover -s tests."""
import contextlib
import io
import unittest
from types import SimpleNamespace

from xvinavbench_client import BenchmarkClient as B
from xvi_navbench.contracts.public import public_command
from xvi_navbench.contracts.legacy import ActionError
from xvi_navbench.contracts.discovery import control_capabilities
from local400.driver import commands, PolicyError
from policy import RandomPolicy


class Controls(unittest.TestCase):
    def test_no_private_controls(self):
        self.assertFalse(hasattr(B, "planner"))
        caps = control_capabilities(SimpleNamespace(
            walk_source="sonic_planner", turn_source="recorded", reverse_path=True), head_actuated=True)
        self.assertEqual(set(caps["control_levels"]), {"primitive", "path"})
        self.assertEqual(set(caps["primitive_operations"]), {"turn", "forward", "backward", "head_pitch"})
        for wire in ({"kind": "planner"}, {"kind": "poses"}, {"action_type": "planner_command"},
                     {"action_type": "sonic_pose"}, None, {"kind": "invalid"}):
            with self.subTest(wire=wire), self.assertRaises((ActionError, ValueError)):
                public_command(wire)

    def test_straight_moves(self):
        for d in (0.001, 0.25, 0.4, 0.75, 1.0):
            f = public_command(B.forward(d))
            b = public_command(B.backward(d))
            self.assertEqual(b.action["trajectory"], [[-d, 0, 0]])
            self.assertEqual(f.action["trajectory"], [[d, 0, 0]])
            self.assertEqual(b.action["motion_mode"], "reverse")
        for d in (0, -0.01, float("inf"), True):
            for make in (B.forward, B.backward):
                with self.assertRaises((ActionError, ValueError)):
                    public_command(make(d))

    def test_path(self):
        for reverse in (True, False):
            for follow in (True, False):
                path = public_command(B.path([[-2.0 if reverse else 2.0, 0, 0]],
                                            reverse=reverse, follow_original_path_after_turn=follow))
                self.assertEqual(path.reverse, reverse)
                self.assertEqual(path.follow_original_path_after_turn, follow)
                self.assertAlmostEqual(abs(path.action["trajectory"][-1][0]), 1)

    def test_groups(self):
        self.assertEqual(commands("STOP"), ([], True))
        group = [B.backward(), B.turn(30), B.path([[0.25, 0, 0]]), B.head_pitch(0)]
        self.assertEqual(commands(group * 2 + ["STOP"]), (group * 2, True))
        many = B.path([[0.25, 0, 0], [0.50, 0, 0]])
        self.assertEqual(commands(many), ([many], False))
        for bad in ([], [many, B.turn(30)], [B.turn(30)] * 9 + ["STOP"], ["STOP", B.turn(30)]):
            with self.assertRaises(PolicyError):
                commands(bad)

    def test_saved_labels_do_not_limit_the_deck(self):
        expected = {"forward", "turn", "backward", "head_pitch", "path", "reverse"}
        with contextlib.redirect_stderr(io.StringIO()):
            for profile in ("discrete", "trajectory", "navigation", "unified"):
                for seed in range(25):
                    policy = RandomPolicy(seed=seed, action_profile=profile, max_steps=9)
                    policy.reset({"instruction": "walk on the test floor"})
                    operations = set()
                    for i in range(9):
                        moves, stopped = commands(policy.act(dict(rgb_b64="AQID", step_id=i)))
                        self.assertFalse(stopped)
                        for move in moves:
                            public_command(move)
                            params = move["parameters"]
                            operations.add(params.get("operation") or ("reverse" if params.get("reverse") else "path"))
                    self.assertEqual(operations, expected)
                    self.assertEqual(policy.act(dict(rgb_b64="AQID", step_id=9)), "STOP")

    def test_local_dispatch(self):
        from unittest.mock import Mock
        from xvi_navbench.runtime.worker import AsyncSession
        from xvi_navbench.runtime.policy_watchdog import PolicyWatchdog
        from xvi_navbench.domain.errors import BenchError

        for group in ([B.backward(), B.turn(30)], [B.turn(-30), B.backward()],
                      [B.head_pitch(0), B.forward(0.25), B.backward()], [B.backward()] * 9):
            with self.subTest(group=group):
                executor = Mock()
                executor.submit.side_effect = lambda *a, **kw: dict(
                    action_id=str(executor.submit.call_count), revision=0)
                s = SimpleNamespace(
                    policy=PolicyWatchdog(), started=True, done=False, finish_requested=False,
                    termination=SimpleNamespace(exhausted=lambda: None), executor=executor,
                    check_policy=lambda **kw: None, publish_runtime=lambda: None,
                )
                AsyncSession.handle(s, "policy/begin", dict(inference_id="group"))
                for index, cmd in enumerate(group):
                    params = dict(action=cmd, request_id=str(index), source_observation_id="frame",
                                  inference_id="group", decision_remaining=len(group) - index - 1)
                    AsyncSession.handle(s, "actions", params)
                self.assertEqual(s.policy.remaining, 0)
                self.assertEqual(len(s.policy.completed), 1)
                with self.assertRaises(BenchError):
                    AsyncSession.handle(s, "actions", dict(params, request_id="extra"))
                for endpoint in ("actions", "actions/1/updates"):
                    with self.assertRaises(ActionError):
                        AsyncSession.handle(s, endpoint, dict(params, action={"kind": "planner"}))
                self.assertEqual(executor.submit.call_count, len(group))
                executor.update.assert_not_called()
