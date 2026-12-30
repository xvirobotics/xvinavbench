"""Client-only checks. Exercise the same factory used by the CLI and Home10."""

import io
import math
import os
import unittest
from contextlib import ExitStack, redirect_stderr
from unittest.mock import Mock, patch

import policy
from xvinavbench_client import BenchmarkClient as B, Session, run_group


class PolicyRounds(unittest.TestCase):
    def setUp(self):
        contexts = ExitStack()
        self.addCleanup(contexts.close)
        contexts.enter_context(patch.dict(os.environ, XVI_MAX_STEPS="", XVI_RANDOM_SEED=""))
        contexts.enter_context(redirect_stderr(io.StringIO()))

    def play(self, agent, count=9, episode="test-01"):
        agent.reset({"episode_id": episode})
        moves = [agent.act({"rgb_b64": "AQID", "step_id": step}) for step in range(count)]
        self.assertNotIn("STOP", moves)
        self.assertEqual(agent.act({"jpeg_b64": "AQID", "step_id": count}), "STOP")
        self.assertEqual(len(agent.history), count + 1)
        return moves

    def check_round(self, moves):
        directions, turns, pitches, paths = [], [], [], []
        single_points = 0
        for decision in moves:
            group = isinstance(decision, list)
            if group:
                self.assertTrue(1 <= len(decision) <= 9)
            for action in decision if group else [decision]:
                p = action["parameters"]
                if action["kind"] == "primitive":
                    op = p["operation"]
                    if op == "head_pitch":
                        self.assertTrue(-36 <= p["angle_deg"] <= 25)
                        pitches.append(p["angle_deg"])
                    elif op == "turn":
                        self.assertIn(abs(p["angle_deg"]), (15, 30, 45))
                        turns.append(p["angle_deg"])
                    else:
                        self.assertTrue(0 < p["distance_m"] <= 1)
                        directions.append(op)
                    continue
                self.assertEqual(action["kind"], "path")
                points = p["points"]
                if group:
                    self.assertEqual(len(points), 1)
                    single_points += 1
                    continue
                self.assertGreater(len(points), 1)
                reverse = p.get("reverse", False)
                follow = p.get("follow_original_path_after_turn", False)
                # Check geometry on the wire, independently of policy log labels.
                x, y, _ = points[0]
                yaw = math.atan2(-y, -x) if reverse else math.atan2(y, x)
                if abs(math.degrees(yaw)) <= 45:
                    self.assertFalse(follow)
                    mode = "direct"
                else:
                    mode = "follow" if follow else "reobserve"
                paths.append((reverse, mode))
                previous = 0
                for x, y, angle in points:
                    self.assertAlmostEqual(angle, yaw)
                    self.assertTrue(previous < math.hypot(x, y) <= 1)
                    previous = math.hypot(x, y)
        self.assertCountEqual(directions, ["forward", "backward"])
        self.assertEqual(len(turns), 2)
        self.assertLess(turns[0] * turns[1], 0)
        self.assertEqual(len(pitches), 3)
        self.assertLess(pitches[0] * pitches[1], 0)
        self.assertEqual(pitches[-1], 0)
        self.assertEqual(single_points, 1)
        self.assertCountEqual(paths, [(rev, m) for rev in (True, False)
                                      for m in ("direct", "follow", "reobserve")])

    def test_default_factories_without_environment(self):
        for factory in (policy.create, policy.random_policy):
            self.check_round(self.play(factory()))

    def test_full_rounds_and_random_order(self):
        orders = set()
        for seed in range(100):
            agent = policy.RandomPolicy(seed=seed, max_steps=18)
            moves = self.play(agent, 18)
            self.check_round(moves[:9])
            self.check_round(moves[9:])
            orders.add(tuple(e["family"] for e in agent.history[:9]))
        self.assertGreater(len(orders), 1)

    def test_out_and_back_pairs(self):
        # Ideal motion only. Physics and contact can change the actual position.
        for seed in range(100):
            moves = self.play(policy.RandomPolicy(seed=seed))
            for start in range(0, 8, 2):
                yaw = 0.0
                position = 0j
                for decision in moves[start:start + 2]:
                    for cmd in decision if isinstance(decision, list) else [decision]:
                        p = cmd["parameters"]
                        op = p.get("operation")
                        if op == "head_pitch":
                            continue
                        if op == "turn":
                            yaw += math.radians(p["angle_deg"])
                            continue
                        if op in ("forward", "backward"):
                            distance = p["distance_m"] * (1 if op == "forward" else -1)
                        else:
                            x, y, rotation = p["points"][-1]
                            yaw += rotation
                            if abs(rotation) > math.pi / 4 and not p.get("follow_original_path_after_turn"):
                                continue
                            distance = math.hypot(x, y) * (-1 if p.get("reverse") else 1)
                        position += distance * complex(math.cos(yaw), math.sin(yaw))
                        self.assertLessEqual(abs(position), 0.4 + 1e-9)
                self.assertAlmostEqual(abs(position), 0)

    def test_replay_across_resets_and_workers(self):
        agent = policy.RandomPolicy(seed=0)
        first = self.play(agent)
        self.assertNotEqual(first, self.play(agent, episode="test-02"))
        self.assertEqual(first, self.play(agent))
        for profile in ("discrete", "trajectory", "navigation", "unified"):
            self.assertEqual(first, self.play(policy.RandomPolicy(seed=0, action_profile=profile)))

    def test_limits(self):
        with patch.dict(os.environ, XVI_MAX_STEPS="4", XVI_RANDOM_SEED="31"):
            short = self.play(policy.create(), 4)
            self.assertEqual(short, self.play(policy.RandomPolicy(max_steps=9, seed=31))[:4])
        for limit in (0, -1):
            with self.assertRaises(ValueError):
                policy.RandomPolicy(max_steps=limit)

    def test_group_dispatch_and_failure(self):
        commands = [B.head_pitch(0), B.backward(0.25), B.turn(-30), "STOP"]
        with patch("xvinavbench_client._client.execute", return_value=({"step_id": 1}, True)) as send:
            _, stopped = run_group(None, None, {}, commands, 0.1, "key")
            self.assertTrue(stopped)
            calls = send.call_args_list
            self.assertEqual([c.args[3] for c in calls], commands[:-1])
            self.assertEqual([c.kwargs["decision_remaining"] for c in calls], [3, 2, 1])
            self.assertEqual({c.kwargs["inference_id"] for c in calls}, {"key"})
            send.reset_mock()
            send.return_value = ({"step_id": 2}, False)
            _, stopped = run_group(None, None, {}, commands, 0.1, "key")
            self.assertFalse(stopped)
            send.assert_called_once()
            for invalid in ([], ["STOP", B.turn(30)], [B.backward()] * 9 + ["STOP"],
                            [B.path([[0.1, 0, 0], [0.2, 0, 0]])]):
                with self.assertRaises(ValueError):
                    run_group(None, None, {}, invalid, 0.1, "key")
            send.assert_called_once()

    def test_action_lifecycle_is_separate_from_stop(self):
        session = Mock(spec=Session)
        session.call.return_value = {"action": {}}
        cmd = B.path([[0.2, 0, 0]])
        Session.update_action(session, "a", cmd, expected_revision=2, source_observation_id="f", request_id="u")
        session.call.assert_called_once_with("/actions/a/updates", dict(
            action=cmd, expected_revision=2, source_observation_id="f", request_id="u"))
        Session.cancel_action(session, "a", request_id="c")
        session.call.assert_called_with("/actions/a/cancel", {"request_id": "c"})

    def test_remote_parallelism_default_and_sharding(self):
        import tempfile
        from pathlib import Path

        args = policy._parse_args(["--mode", "remote"])
        self.assertEqual(args.parallelism, 36)

        bad_args = policy._parse_args(["--mode", "remote", "--parallelism", "49"])
        with self.assertRaises(ValueError):
            policy._run_remote(bad_args)

        calls = []

        class FakeRun:
            def __init__(self, client, rid="run1", token="tok1"):
                self.client = client
                self.id = rid
                self.token = token
                self.admission = None

            def status(self):
                return {
                    "state": "running",
                    "completed_episodes": 0,
                    "requested_episodes": 1640,
                    "authorization": {"state": "active", "parallelism": 36},
                    "spec": {"control_profile": "navigation", "parallelism": 24},
                }

            def save_credentials(self, path):
                Path(path).write_text('{"api_url":"https://x","run_id":"run1","run_token":"tok1"}')

            def run_parallel(self, handler, *, parallelism=12, **kwargs):
                calls.append(parallelism)
                if self.admission:
                    with self.admission(type("E", (), {"is_set": lambda s: False})()) as ok:
                        if ok:
                            sess = Mock()
                            sess.id = f"s-{len(calls)}"
                            sess.task = {"episode_id": f"ep-{len(calls)}"}
                            sess.observation = {"step_id": 0, "rgb_b64": "AQID", "done": True}
                            sess.wait_terminal.return_value = {"state": "completed"}
                            handler(sess)

            def session_report(self, sid):
                return {"session_id": sid}

            def download(self, *a, **kw):
                pass

        class FakeClient(B):
            def __init__(self, url):
                self.url = url

            def application(self, aid, tok):
                return {"state": "approved", "approval": {"parallelism": 36}, "authorization": {"parallelism": 36}}

            def create_approved_run(self, aid, tok, parallelism=None):
                self.created_parallelism = parallelism
                return FakeRun(self)

            def resume_run(self, rid, tok):
                return FakeRun(self, rid, tok)

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            run_args = policy._parse_args([
                "--mode", "remote",
                "--application-id", "app1",
                "--access-token", "tok1",
                "--max-episodes", "2",
                "--parallelism", "36",
                "--out", tmp,
            ])
            with patch("policy.B", FakeClient), patch("xvinavbench_client.next_frames", return_value=[]):
                # With max_episodes=2, workers clamps cleanly to 2 ([2]).
                rc = policy._run_remote(run_args)
            self.assertEqual(rc, 0)
            self.assertEqual(calls, [2])

            calls.clear()
            run_args2 = policy._parse_args([
                "--mode", "remote",
                "--application-id", "app1",
                "--access-token", "tok1",
                "--max-episodes", "1640",
                "--out", str(Path(tmp) / "run2"),
            ])
            with patch("policy.B", FakeClient), patch("xvinavbench_client.next_frames", return_value=[]):
                rc2 = policy._run_remote(run_args2)
            self.assertEqual(rc2, 0)
            self.assertEqual(sorted(calls), [12, 12, 12])

    def test_remote_resume_after_user_cancel_same_id_and_token(self):
        import tempfile
        from pathlib import Path

        events = []

        class FakeRun:
            def __init__(self, client, rid="run-existing", token="tok"):
                self.client = client
                self.id = rid
                self.token = token
                self.resumed = False

            def status(self):
                return {
                    "state": "running" if self.resumed else "cancelled",
                    "completed_episodes": 10,
                    "requested_episodes": 1640,
                    "authorization": {
                        "state": "active" if self.resumed else "paused",
                        "reason": None if self.resumed else "user_cancel",
                        "parallelism": 36,
                    },
                    "spec": {"parallelism": 36},
                }

            def resume(self):
                self.resumed = True
                events.append(("resume", self.id, self.token))

            def save_credentials(self, path):
                Path(path).write_text(f'{{"api_url":"https://x","run_id":"{self.id}","run_token":"{self.token}"}}')

        class FakeClient:
            def __init__(self, url):
                self.url = url

            def application(self, aid, tok):
                return {
                    "id": aid,
                    "state": "approved",
                    "run_id": "run-existing",
                    "authorization": {"state": "paused", "reason": "user_cancel", "parallelism": 36},
                }

            def resume_run(self, rid, tok):
                events.append(("resume_run", rid, tok))
                return FakeRun(self, rid, tok)

        with tempfile.TemporaryDirectory() as tmp:
            fresh_dir = Path(tmp) / "fresh_dir"
            fresh_dir.mkdir(parents=True, exist_ok=True)
            # 1. Re-running with same application_id + access_token without credentials.json
            args1 = policy._parse_args([
                "--mode", "remote",
                "--application-id", "app-1",
                "--access-token", "xvi_live_tok",
                "--out", str(fresh_dir),
            ])
            with patch("policy.B", FakeClient):
                _, run, st, finished, code = policy._connect_or_resume_run(args1, fresh_dir)
            self.assertEqual(code, 0)
            self.assertFalse(finished)
            self.assertEqual(run.id, "run-existing")
            self.assertEqual(st["state"], "running")

            by_rid = Path(tmp) / "by_rid"
            by_rid.mkdir(parents=True, exist_ok=True)
            # 2. Re-running with explicit --run-id + --access-token
            args2 = policy._parse_args([
                "--mode", "remote",
                "--run-id", "run-existing",
                "--access-token", "xvi_live_tok",
                "--out", str(by_rid),
            ])
            with patch("policy.B", FakeClient):
                _, run2, st2, finished2, code2 = policy._connect_or_resume_run(args2, by_rid)
            self.assertEqual(code2, 0)
            self.assertFalse(finished2)
            self.assertEqual(run2.id, "run-existing")
            self.assertEqual(st2["state"], "running")

    def test_client_keepalive_redirects_poll_nonce_and_timeouts(self):
        import json
        import xvinavbench_client as xc
        import xvinavbench_client._client as xc_client

        self.assertEqual(xc.__version__, "0.1.3")
        self.assertEqual(B().url, "https://eval-api.xvinavbench.xvirobotics.com")
        self.assertEqual(
            policy._parse_args(["--mode", "remote"]).api_url,
            "https://eval-api.xvinavbench.xvirobotics.com/api/v1",
        )
        self.assertEqual(
            policy._results_portal_url("https://eval-api.xvinavbench.xvirobotics.com/api/v1"),
            "https://xvinavbench.xvirobotics.com/eval/",
        )

        # 1. _with_poll_nonce appends xvi_poll only to dynamic polling GET routes
        rgb_path = xc_client._with_poll_nonce("/api/v1/sessions/s1/rgb-frames?after=0&timeout_s=2")
        self.assertIn("xvi_poll=", rgb_path)
        self.assertEqual(xc_client._with_poll_nonce(rgb_path), rgb_path)
        self.assertEqual(xc_client._with_poll_nonce("/api/v1/runs/r1/results"), "/api/v1/runs/r1/results")
        self.assertEqual(xc_client._with_poll_nonce("/api/v1/sessions/s1/actions/a1"), "/api/v1/sessions/s1/actions/a1")

        # 2. Same-origin 303 redirect stays on _KeepAlive connection pool without calling urlopen
        class FakeResp:
            def __init__(self, status, headers, payload, will_close=False):
                self.status = status
                self.reason = "OK" if status == 200 else "See Other"
                self.headers = headers
                self._payload = payload
                self.will_close = will_close

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return self._payload

        class FakeConn:
            def __init__(self):
                self.sock = Mock()
                self.timeout = None
                self.requests = []
                self.closed = False
                self._responses = [
                    FakeResp(303, {"Location": "/api/v1/sessions/s1/rgb-frames?after=0&xvi_poll=" + "a" * 32}, b""),
                    FakeResp(200, {"Content-Type": "application/json"}, json.dumps({"frames": [], "done": True}).encode()),
                ]

            def request(self, method, selector, body, headers):
                self.requests.append((method, selector, headers))

            def getresponse(self):
                return self._responses.pop(0)

            def close(self):
                self.closed = True
                self.sock = None

        conn = FakeConn()
        ka = xc_client._KeepAlive("https://xvinavbench.xvirobotics.com")
        ka.idle.put(conn)
        req = xc_client.Request(
            "https://xvinavbench.xvirobotics.com/api/v1/sessions/s1/rgb-frames?after=0",
            headers={"Authorization": "Bearer tok", "Accept-Encoding": "gzip"},
        )
        with patch("xvinavbench_client._client.urlopen", side_effect=AssertionError("urlopen must not be called")):
            with ka.open(req, timeout=12.0) as resp:
                data = json.load(resp)
        self.assertEqual(data, {"frames": [], "done": True})
        self.assertEqual(len(conn.requests), 2)
        self.assertIn("xvi_poll=" + "a" * 32, conn.requests[1][1])
        self.assertFalse(conn.closed)

        # 3. Request headers + bounded socket timeout for short polls and POST /actions
        client = B("https://xvinavbench.xvirobotics.com", timeout=40)
        seen = []

        def fake_open(req_obj, timeout):
            seen.append((req_obj.full_url, dict(req_obj.header_items()), timeout))
            return FakeResp(200, {"Content-Type": "application/json"}, b'{"ok":true}')

        with patch.object(client._keep_alive, "open", side_effect=fake_open):
            client.request("/api/v1/sessions/s1/rgb-frames?after=0&timeout_s=2", token="t")
            client.request("/api/v1/sessions/s1/actions", {"request_id": "r1"}, token="t")
            client.request("/api/v1/sessions/s1/actions/a1?timeout_s=25.0", token="t")

        self.assertIn("xvi_poll=", seen[0][0])
        self.assertEqual(seen[0][1].get("Accept-encoding"), "gzip")
        self.assertEqual(seen[0][1].get("User-agent"), "xvinavbench-client/0.1.3")
        self.assertEqual(seen[0][2], 12.0)
        self.assertEqual(seen[1][2], 15.0)
        self.assertEqual(seen[2][2], 40.0)
