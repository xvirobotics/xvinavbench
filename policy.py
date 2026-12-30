"""Example random policy for XVI NavBench (local server-client loop & remote API).

Each complete nine-decision round exercises the public movement and pitch
primitives, grouped actions, and six path cases. An episode can end early.
After the requested number of decisions the policy returns STOP. Run it in:

1. **Local mode** (default) via ``xvinavbench-server run`` — saves evaluation
   video (``*.mp4``) and metrics (``summary.json``, ``results.csv``,
   ``report.html``, ``episodes/0001/summary.json``) under ``--out``.
2. **Remote mode** via ``BenchmarkClient`` — connects to the official HTTP
   server using credentials or an access token, saves ``metrics.json``, and
   downloads available episode artifacts under ``--out``.

Usage (local server-client loop):
    xvinavbench-server --home ./XVI-Home10 run --policy policy.py:create --episode 1 --out ./runs/random_ep1
    # Or via this script's standalone CLI (prints saved video & metrics summary):
    python policy.py --mode local --home ./XVI-Home10 --episode 1 --out ./runs/random_ep1 --seed 42 --max-steps 9

Usage (remote official server):
    python policy.py --mode remote --api-url https://eval-api.xvinavbench.xvirobotics.com/api/v1 \
        --credentials credentials.json --out ./runs/remote_random --seed 42 --max-steps 9

Environment variables (read by ``create()`` / ``random_policy()``):
    XVI_MAX_STEPS       Maximum decision calls before returning "STOP" (default: 9)
    XVI_RANDOM_SEED     Optional integer RNG seed for reproducible action decks
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import base64
import importlib
import importlib.util
import inspect
import json
import math
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from xvinavbench_client import BenchmarkClient as B

_ROUND_SIZE = 9
_PATH_WAYPOINTS = 8
_TURN_DEGREES = (15, 30, 45)


def _env_int(name: str, default: int | None) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return int(raw)


def _path(distance: float, angle: int = 0, *, follow: bool = False) -> dict[str, Any]:
    """Build a straight path. A negative distance reverses travel, not facing."""
    yaw = math.radians(angle)
    dx = distance * math.cos(yaw) / _PATH_WAYPOINTS
    dy = distance * math.sin(yaw) / _PATH_WAYPOINTS
    points = [[dx * i, dy * i, yaw] for i in range(1, _PATH_WAYPOINTS + 1)]
    return B.path(points, reverse=distance < 0, follow_original_path_after_turn=follow)


def _action_round(rng: random.Random) -> list[tuple[str, Any]]:
    """Shuffle short out-and-back pairs to limit drift in a blind smoke test."""
    turn = rng.choice(_TURN_DEGREES) * rng.choice((-1, 1))
    distance = rng.choice((0.25, 0.30, 0.35))
    align = rng.choice((-75, -60, 60, 75))
    heading = rng.choice((-75, -60, 60, 75))
    forward = rng.choice((0.30, 0.35, 0.40))
    reverse = rng.choice((0.30, 0.35, 0.40))

    # Each pair uses two policy decisions. The second uses a fresh observation.
    pairs = [
        [
            ("turn_forward", [B.head_pitch(rng.choice((10, 15, 25))), B.turn(turn), B.forward(distance)]),
            ("backward_turn", [B.head_pitch(rng.choice((-10, -20, -36))), B.backward(distance), B.turn(-turn)]),
        ],
        [
            ("path_forward_follow", _path(forward, heading, follow=True)),
            ("path_reverse_direct", _path(-forward)),
        ],
        [
            ("path_reverse_follow", _path(-reverse, -heading, follow=True)),
            ("path_forward_direct", _path(reverse)),
        ],
        [
            ("path_forward_reobserve", _path(forward, align)),
            ("path_reverse_reobserve", _path(-reverse, -align)),
        ],
    ]
    rng.shuffle(pairs)
    decisions = [decision for pair in pairs for decision in pair]
    decisions.append(("level_and_path", [B.head_pitch(0), B.path([[0.25, 0.0, 0.0]])]))
    return decisions


def _describe_action(action: Any) -> str:
    if action == "STOP":
        return "STOP"
    if isinstance(action, list):
        parts = [_describe_action(item) for item in action]
        return f"group[{len(parts)}]({', '.join(parts)})"
    if isinstance(action, dict):
        kind = action.get("kind", "?")
        params = action.get("parameters", {})
        if kind == "primitive":
            op = params.get("operation", "?")
            detail = {k: v for k, v in params.items() if k != "operation"}
            return f"{op}({detail})"
        if kind == "path":
            rev = " reverse=True" if params.get("reverse") else ""
            pts = params.get("points", [])
            follow = " follow_after_turn=True" if params.get("follow_original_path_after_turn") else ""
            return f"path({len(pts)} pts{rev}{follow})"
        return f"{kind}"
    return repr(action)


class BasePolicy(ABC):
    """Abstract base class for XVI NavBench policies.

    Subclass this class in your own file (for example ``my_policy.py``),
    override :meth:`reset` (calling ``super().reset(task)``) and :meth:`act`,
    and expose a ``create()`` factory function.

    Run locally or remotely via:
        xvinavbench-server --home ./XVI-Home10 run --policy ./my_policy.py:create --limit 10 --out ./runs/my_local
        python policy.py --mode remote --policy ./my_policy.py:create --max-episodes 1640 --out ./runs/my_model
    """

    def __init__(self, action_profile: str = "navigation") -> None:
        self.action_profile = (action_profile or "navigation").strip().lower()
        self.episode_idx = 0
        self.step = 0
        self.instruction = ""
        self.task: dict[str, Any] = {}
        self.history: list[dict[str, Any]] = []

    @staticmethod
    def decode_rgb_bytes(observation: dict[str, Any]) -> bytes:
        """Decode the JPEG RGB frame carried in ``rgb_b64`` or ``jpeg_b64``."""
        rgb_b64 = observation.get("rgb_b64") or observation.get("jpeg_b64")
        if not rgb_b64:
            raise ValueError("Missing rgb_b64/jpeg_b64 in observation")
        return base64.b64decode(rgb_b64, validate=True)

    def record_action(self, action: Any, **extra: Any) -> None:
        """Record a decision summary into ``self.history`` for metrics logging."""
        entry: dict[str, Any] = {"decision": self.step, "summary": _describe_action(action), **extra}
        if action == "STOP":
            entry.setdefault("action", "STOP")
        self.history.append(entry)

    def reset(self, task: dict[str, Any]) -> None:
        """Reset per-episode state before the first observation."""
        self.episode_idx += 1
        self.step = 0
        self.task = dict(task)
        self.instruction = str(task.get("instruction", ""))
        self.history = []

    @abstractmethod
    def act(self, observation: dict[str, Any]) -> Any:
        """Return an XVI action dict, a grouped list of action dicts, or ``"STOP"``."""

    @classmethod
    def cli(cls, argv: list[str] | None = None) -> int:
        """Run this policy subclass directly from the command line.

        Add ``if __name__ == "__main__": raise SystemExit(MyPolicy.cli())`` to your file,
        then run:
            python my_policy.py --mode remote --max-episodes 1640 --out ./runs/my_model
            python my_policy.py --mode local --home ./XVI-Home10 --episode 1 --out ./runs/my_local
        """
        args = _parse_args(argv)
        if args.mode == "local":
            spec = args.policy or f"{Path(inspect.getfile(cls)).resolve()}:{cls.__name__}"
            return _run_local(args, default_policy_spec=spec)
        return _run_remote(args, default_factory=cls)


class RandomPolicy(BasePolicy):
    """Random baseline exercising every allowed XVI NavBench action family."""

    def __init__(
        self,
        max_steps: int | None = None,
        seed: int | None = None,
        action_profile: str = "navigation",
    ) -> None:
        super().__init__(action_profile=action_profile)
        if max_steps is None:
            max_steps = _env_int("XVI_MAX_STEPS", None)
        self.max_steps = _ROUND_SIZE if max_steps is None else max_steps
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.base_seed = seed if seed is not None else _env_int("XVI_RANDOM_SEED", None)
        self.rng = random.Random(self.base_seed)
        self.deck: list[tuple[str, Any]] = []

    def reset(self, task: dict[str, Any]) -> None:
        super().reset(task)
        # Remote workers create a fresh policy per episode. Use a stable ID so
        # the same seed works across worker counts and resumed runs.
        ep_id = task.get("episode_id") or self.episode_idx
        ep_seed = None if self.base_seed is None else f"{self.base_seed}:{ep_id}"
        self.rng = random.Random(ep_seed)
        self.deck = _action_round(self.rng)
        print(
            f"[RandomPolicy] reset episode={ep_id} max_steps={self.max_steps} "
            f"seed={ep_seed} "
            f"deck={[name for name, _ in self.deck]}",
            file=sys.stderr,
            flush=True,
        )

    def act(self, observation: dict[str, Any]) -> Any:
        jpeg_bytes = self.decode_rgb_bytes(observation)

        step_id = observation.get("step_id")
        prev_status = observation.get("previous_action_status")

        if self.step >= self.max_steps:
            self.record_action("STOP", family="stop")
            print(
                f"[RandomPolicy] decision={self.step} sim_step={step_id} "
                f"prev={prev_status} rgb_bytes={len(jpeg_bytes)} -> STOP",
                file=sys.stderr,
                flush=True,
            )
            return "STOP"

        if not self.deck:
            self.deck = _action_round(self.rng)
        family, action = self.deck.pop(0)
        self.step += 1
        desc = _describe_action(action)
        self.record_action(action, family=family)
        print(
            f"[RandomPolicy] decision={self.step}/{self.max_steps} sim_step={step_id} "
            f"prev={prev_status} rgb_bytes={len(jpeg_bytes)} family={family} -> {desc}",
            file=sys.stderr,
            flush=True,
        )
        return action


class MotionCheck(BasePolicy):
    """Minimal 3-step physical smoke test (turn, forward, STOP)."""

    def __init__(self, action_profile: str = "navigation") -> None:
        super().__init__(action_profile=action_profile)
        self.steps = iter(())

    def reset(self, task: dict[str, Any]) -> None:
        super().reset(task)
        self.steps = iter((B.turn(15), B.forward(0.25), "STOP"))

    def act(self, observation: dict[str, Any]) -> Any:
        self.decode_rgb_bytes(observation)
        action = next(self.steps)
        self.step += 1
        self.record_action(action)
        return action


def create() -> RandomPolicy:
    """Default factory for ``xvinavbench-server run --policy policy.py:create``."""
    return RandomPolicy()


def random_policy() -> RandomPolicy:
    """Alias factory for ``RandomPolicy``."""
    return RandomPolicy()


def check() -> MotionCheck:
    """3-step smoke-test factory for ``xvinavbench-server run --policy policy.py:check``."""
    return MotionCheck()


def _summarize_local_outputs(out_dir: Path) -> None:
    print(f"\n=== Saved evaluation outputs: {out_dir} ===")
    for name in ("summary.json", "results.csv", "report.html"):
        p = out_dir / name
        if p.is_file():
            print(f"  {name}: {p} ({p.stat().st_size} bytes)")
    summary_path = out_dir / "summary.json"
    if summary_path.is_file():
        print("  summary.json:", summary_path.read_text().strip())
    for ep_sum in sorted(out_dir.glob("episodes/*/summary.json")):
        print(f"  {ep_sum.relative_to(out_dir)}:", ep_sum.read_text().strip())
    videos = sorted(out_dir.rglob("*.mp4"))
    if videos:
        print("  Videos:")
        for v in videos:
            print(f"    {v} ({v.stat().st_size} bytes)")
    else:
        print("  Videos: none found (check --no-video / ffmpeg)")


def _run_local(args: argparse.Namespace, default_policy_spec: str | None = None) -> int:
    server_bin = shutil.which("xvinavbench-server")
    if not server_bin:
        print("xvinavbench-server not found on PATH. Activate the xvinavbench conda env.", file=sys.stderr)
        return 1
    env = os.environ.copy()
    env.setdefault("ACCEPT_EULA", "Y")
    env["XVI_MAX_STEPS"] = str(args.max_steps)
    if args.seed is not None:
        env["XVI_RANDOM_SEED"] = str(args.seed)

    out_dir = Path(args.out).expanduser().resolve()
    policy_spec = args.policy or default_policy_spec or f"{Path(__file__).resolve()}:{args.factory}"
    cmd = [
        server_bin,
        "--home",
        str(Path(args.home).expanduser().resolve()),
        "run",
        "--policy",
        policy_spec,
        "--episode",
        str(args.episode),
        "--out",
        str(out_dir),
        "--gpu",
        str(args.gpu),
        "--model-id",
        args.model_id,
    ]
    if args.no_video:
        cmd.append("--no-video")
    if args.no_third_person:
        cmd.append("--no-third-person")
    if args.resume:
        cmd.append("--resume")

    print("Running:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, env=env)
    _summarize_local_outputs(out_dir)
    return proc.returncode


def _load_policy_factory(spec: str) -> Any:
    """Load a policy factory from ``path/to/my_policy.py:create`` or ``pkg.mod:create``."""
    if ":" not in spec:
        raise ValueError(f"--policy must use FILE:FACTORY or MODULE:FACTORY format, got {spec!r}")
    target, attr = spec.rsplit(":", 1)
    target_path = Path(target).expanduser()
    if target_path.suffix == ".py" or target_path.is_file():
        resolved = target_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Policy file not found: {resolved}")
        parent = str(resolved.parent)
        if parent not in sys.path:
            sys.path.insert(0, parent)
        mod_spec = importlib.util.spec_from_file_location(f"xvi_user_policy_{resolved.stem}", resolved)
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Could not load module spec from {resolved}")
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target)
    factory = getattr(mod, attr)
    if not callable(factory):
        raise TypeError(f"Policy factory {spec!r} is not callable")
    return factory


def _normalize_api_url(url: str) -> str:
    u = url.rstrip("/")
    return u[:-7] if u.endswith("/api/v1") else u


_LOG_LOCK = threading.Lock()


def _rlog(msg: str, *, err: bool = False) -> None:
    """Thread-safe timestamped logger for remote submission output."""
    stream = sys.stderr if err else sys.stdout
    with _LOG_LOCK:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=stream, flush=True)


def _format_duration(seconds: float) -> str:
    """Format elapsed or ETA seconds concisely (e.g. 12.3s, 4m05s, 1h12m)."""
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    total = int(round(seconds))
    if total < 3600:
        m, s = divmod(total, 60)
        return f"{m}m{s:02d}s"
    h, rem = divmod(total, 3600)
    m = rem // 60
    return f"{h}h{m:02d}m"


def _results_portal_url(api_url: str) -> str:
    """Return the live web viewer URL matching the target API server."""
    if "xvinavbench.xvirobotics.com" in api_url:
        return "https://xvinavbench.xvirobotics.com/eval/"
    return f"{api_url.rstrip('/')}/eval/"


_TERMINAL_RUN_STATES = ("completed", "incomplete", "failed")


def _run_disposition(
    run_state: str | None,
    auth: dict[str, Any] | None,
    app_state: str | None = None,
    complete: bool | None = None,
) -> tuple[bool, bool]:
    """Return (finished, blocked_by_operator) so user-cancelled/paused runs can resume."""
    auth = auth or {}
    auth_state = auth.get("state")
    auth_reason = auth.get("reason")
    if app_state in ("revoked", "rejected") or auth_reason == "operator_revoked":
        return True, True
    if auth_state in ("revoked", "expired") and auth_reason != "user_cancel":
        return True, True
    if complete is True or run_state in _TERMINAL_RUN_STATES:
        return True, False
    return False, False


def _write_remote_summary(out_dir: Path, run: Any, st: dict[str, Any]) -> Path:
    try:
        summary = run.results()
    except Exception:
        summary = st
    summary_path = out_dir / "remote_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    return summary_path


def _connect_or_resume_run(
    args: argparse.Namespace,
    out_dir: Path,
) -> tuple[str | None, Any, dict[str, Any], bool, int]:
    """Connect to a remote run, auto-resuming from saved credentials when present.

    Returns (api_url, run, status, already_finished, exit_code).
    """
    default_creds = out_dir / "credentials.json"
    creds_path = (
        Path(args.credentials).expanduser()
        if args.credentials
        else (default_creds if default_creds.is_file() else None)
    )

    if creds_path is not None and creds_path.is_file():
        _rlog(f"[remote] loading saved credentials from {creds_path} ...")
        creds = json.loads(creds_path.read_text())
        api_url = _normalize_api_url(creds.get("api_url") or args.api_url)
        _rlog(f"[remote] connecting to {api_url} (run_id={creds['run_id']}) ...")
        client = B(api_url)
        run = client.resume_run(creds["run_id"], creds["run_token"])
        st = run.status()
        run_state = st.get("state")
        grant = st.get("authorization") or {}
        grant_state = grant.get("state")
        finished, blocked = _run_disposition(run_state, grant, complete=st.get("complete"))
        if blocked:
            _rlog(
                f"[remote] run_id={run.id} authorization is {grant_state} "
                f"(reason={grant.get('reason')}).",
                err=True,
            )
            return api_url, run, st, False, 2
        if finished:
            summary_path = _write_remote_summary(out_dir, run, st)
            completed = st.get("completed_episodes")
            requested = st.get("requested_episodes")
            _rlog(
                f"[remote] run_id={run.id} is already finished "
                f"(state={run_state}, completed={completed}/{requested})."
            )
            _rlog(f"[remote] summary saved to {summary_path}")
            _rlog(f"[remote] view results at {_results_portal_url(api_url)}")
            return api_url, run, st, True, 0
        if run_state in ("paused", "cancelled") or grant_state == "paused":
            _rlog(f"[remote] run_id={run.id} is {run_state} — auto-resuming ...")
            run.resume()
            st = run.status()
            _rlog(
                f"[remote] auto-resumed run_id={run.id} "
                f"(state={st.get('state')}, grant={(st.get('authorization') or {}).get('state')})"
            )
        return api_url, run, st, False, 0

    if args.run_id and args.access_token:
        api_url = _normalize_api_url(args.api_url)
        client = B(api_url)
        _rlog(f"[remote] connecting to {api_url} (run_id={args.run_id}) ...")
        run = client.resume_run(args.run_id, args.access_token)
        run.save_credentials(default_creds)
        st = run.status()
        run_state = st.get("state")
        grant = st.get("authorization") or {}
        grant_state = grant.get("state")
        finished, blocked = _run_disposition(run_state, grant, complete=st.get("complete"))
        if blocked:
            _rlog(
                f"[remote] run_id={run.id} authorization is {grant_state} "
                f"(reason={grant.get('reason')}).",
                err=True,
            )
            return api_url, run, st, False, 2
        if finished:
            summary_path = _write_remote_summary(out_dir, run, st)
            completed = st.get("completed_episodes")
            requested = st.get("requested_episodes")
            _rlog(
                f"[remote] run_id={run.id} is already finished "
                f"(state={run_state}, completed={completed}/{requested})."
            )
            _rlog(f"[remote] summary saved to {summary_path}")
            _rlog(f"[remote] view results at {_results_portal_url(api_url)}")
            return api_url, run, st, True, 0
        if run_state in ("paused", "cancelled") or grant_state == "paused":
            _rlog(f"[remote] run_id={run.id} is {run_state} — auto-resuming ...")
            run.resume()
            st = run.status()
            _rlog(
                f"[remote] auto-resumed run_id={run.id} "
                f"(state={st.get('state')}, grant={(st.get('authorization') or {}).get('state')})"
            )
        return api_url, run, st, False, 0

    if not (args.api_url and args.application_id and args.access_token):
        _rlog(
            "Remote mode requires either --credentials FILE (or existing <out>/credentials.json), "
            "--run-id + --access-token, or --api-url + --application-id + --access-token.",
            err=True,
        )
        return None, None, {}, False, 2

    api_url = _normalize_api_url(args.api_url)
    client = B(api_url)
    _rlog(f"[remote] checking application {args.application_id} on {api_url} ...")
    app = client.application(args.application_id, args.access_token)
    existing_run_id = app.get("run_id")
    if existing_run_id:
        app_state = app.get("state")
        auth = app.get("authorization") or {}
        auth_state = auth.get("state")
        _, blocked = _run_disposition(None, auth, app_state=app_state)
        if blocked:
            _rlog(
                f"[remote] application {args.application_id} / run_id={existing_run_id} "
                f"authorization is {auth_state} (state={app_state}, reason={auth.get('reason')}).",
                err=True,
            )
            return api_url, None, app, False, 2
        _rlog(
            f"[remote] reusing existing run_id={existing_run_id} for application "
            f"{args.application_id} with provided access token ..."
        )
        run = client.resume_run(existing_run_id, args.access_token)
        run.save_credentials(default_creds)
        st = run.status()
        run_state = st.get("state")
        grant = st.get("authorization") or {}
        grant_state = grant.get("state")
        finished, blocked = _run_disposition(run_state, grant, app_state=app_state, complete=st.get("complete"))
        if blocked:
            _rlog(
                f"[remote] run_id={run.id} authorization is {grant_state} "
                f"(reason={grant.get('reason')}).",
                err=True,
            )
            return api_url, run, st, False, 2
        if finished:
            summary_path = _write_remote_summary(out_dir, run, st)
            completed = st.get("completed_episodes")
            requested = st.get("requested_episodes")
            _rlog(
                f"[remote] run_id={run.id} is already finished "
                f"(state={run_state}, completed={completed}/{requested})."
            )
            _rlog(f"[remote] summary saved to {summary_path}")
            _rlog(f"[remote] view results at {_results_portal_url(api_url)}")
            return api_url, run, st, True, 0
        if run_state in ("paused", "cancelled") or grant_state == "paused":
            _rlog(f"[remote] run_id={run.id} is {run_state} — auto-resuming ...")
            run.resume()
            st = run.status()
            _rlog(
                f"[remote] auto-resumed run_id={run.id} "
                f"(state={st.get('state')}, grant={(st.get('authorization') or {}).get('state')})"
            )
        return api_url, run, st, False, 0

    approval = app.get("approval") or {}
    auth = app.get("authorization") or {}
    approved_par = auth.get("parallelism") or approval.get("parallelism")
    requested_par = min(args.parallelism, int(approved_par)) if approved_par else args.parallelism
    _rlog(f"[remote] creating approved run (parallelism={requested_par}) ...")
    run = client.create_approved_run(
        args.application_id,
        args.access_token,
        parallelism=requested_par,
    )
    run.save_credentials(default_creds)
    _rlog(f"[remote] saved run credentials to {default_creds} (keep this file to auto-resume)")
    st = run.status()
    return api_url, run, st, False, 0


def _run_remote(args: argparse.Namespace, default_factory: Any = None) -> int:
    from xvinavbench_client import execute, next_frames, run_group

    if not 1 <= args.parallelism <= 48:
        raise ValueError("--parallelism must be between 1 and 48")

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    api_url, run, st, already_finished, code = _connect_or_resume_run(args, out_dir)
    if already_finished or code != 0 or run is None:
        return code

    approved_cap = (st.get("authorization") or {}).get("parallelism") or (st.get("spec") or {}).get("parallelism")
    max_allowed = int(approved_cap) if approved_cap else args.parallelism
    workers = max(1, min(args.parallelism, max_allowed, max(1, args.max_episodes)))
    client_chunks: list[int] = []
    remaining_workers = workers
    while remaining_workers > 0:
        take = min(12, remaining_workers)
        client_chunks.append(take)
        remaining_workers -= take

    profile = args.profile or (st.get("spec") or {}).get("control_profile") or "navigation"
    if args.policy:
        factory = _load_policy_factory(args.policy)
        policy_label = f"custom ({args.policy})"
    elif default_factory is not None and default_factory is not RandomPolicy:
        factory = default_factory
        policy_label = default_factory.__name__
    else:
        factory = None
        policy_label = "RandomPolicy"
    factory_takes_profile = bool(factory and "action_profile" in inspect.signature(factory).parameters)

    creds_display = (
        Path(args.credentials).expanduser().resolve()
        if args.credentials
        else (out_dir / "credentials.json")
    )
    portal_url = _results_portal_url(api_url)
    initial_completed = int(st.get("completed_episodes") or 0)
    total_requested = int(st.get("requested_episodes") or 0)
    initial_pct = (100.0 * initial_completed / total_requested) if total_requested > 0 else 0.0
    server_progress = (
        f"{initial_completed}/{total_requested} ({initial_pct:.1f}%)"
        if total_requested > 0
        else f"{initial_completed} completed"
    )

    with _LOG_LOCK:
        print("=" * 72, flush=True)
        print("XVI NavBench Remote Evaluation", flush=True)
        print(f"  Run ID         : {run.id}", flush=True)
        print(f"  Server State   : {st.get('state', 'active')} — {server_progress}", flush=True)
        print(f"  API URL        : {api_url}", flush=True)
        print(f"  Policy         : {policy_label}", flush=True)
        print(f"  Parallelism    : {workers} requested={args.parallelism} (groups={client_chunks}, max_episodes={args.max_episodes})", flush=True)
        print(f"  Output Dir     : {out_dir}", flush=True)
        print(f"  Credentials    : {creds_display}", flush=True)
        print(f"  Live View      : {portal_url} (View Previous Results)", flush=True)
        print("=" * 72, flush=True)

    def _make_policy() -> BasePolicy:
        if factory is not None:
            return factory(action_profile=profile) if factory_takes_profile else factory()
        return RandomPolicy(
            max_steps=args.max_steps,
            seed=args.seed,
            action_profile=profile,
        )

    reports: list[dict[str, Any]] = []
    lock = threading.Lock()
    cond = threading.Condition(lock)
    active_claims = 0
    exhausted = False
    session_completed = 0
    session_failed = 0
    in_flight = 0
    interrupted = False
    worker_seq = 0
    worker_tls = threading.local()
    run_t0 = time.monotonic()

    def _worker_id() -> int:
        nonlocal worker_seq
        wid = getattr(worker_tls, "wid", None)
        if wid is None:
            with lock:
                worker_seq += 1
                wid = worker_seq
            worker_tls.wid = wid
        return wid

    def _progress_str() -> str:
        # Caller holds lock.
        done = initial_completed + session_completed
        elapsed = time.monotonic() - run_t0
        if total_requested > 0:
            pct = 100.0 * min(done, total_requested) / total_requested
            remaining = max(0, total_requested - done)
            if remaining == 0:
                eta = "0.0s"
            elif session_completed > 0:
                rate = session_completed / max(elapsed, 1e-6)
                eta = _format_duration(remaining / rate)
            else:
                eta = "estimating"
            return f"{done}/{total_requested} ({pct:.1f}%) | active={in_flight} | elapsed={_format_duration(elapsed)} | eta={eta}"
        return f"done={done} | active={in_flight} | elapsed={_format_duration(elapsed)}"

    def _handle_session(session: Any) -> str:
        nonlocal in_flight, session_completed, session_failed
        worker_id = _worker_id()
        task = session.task or {}
        ep_id = str(task.get("episode_id") or session.id)[:12]
        sid = str(session.id)[:8]
        scene = str(task.get("scene_id") or task.get("scene") or "-")
        family = str(task.get("task_family") or task.get("family") or "-")
        raw_instr = " ".join(str(task.get("instruction") or "").split())
        instr_preview = raw_instr if len(raw_instr) <= 72 else raw_instr[:69] + "..."
        ep_t0 = time.monotonic()
        decision_idx = 0
        stop_reason = "stream_ended"

        with lock:
            in_flight += 1

        policy = _make_policy()
        try:
            policy.reset(session.task)
            frames = next_frames(session, decisions_only=True)
            obs = session.observation
            if obs is None:
                obs = session.observe()
            _rlog(
                f'[remote][w{worker_id}] START ep={ep_id} session={sid} '
                f'scene={scene} family={family} | "{instr_preview}"'
            )
            while obs and not obs.get("done"):
                key = uuid.uuid4().hex
                try:
                    session.call("/policy/begin", dict(inference_id=key, request_id=uuid.uuid4().hex))
                except Exception as exc:
                    status = getattr(exc, "status", None)
                    msg = str(exc).lower()
                    if not (status == 404 or (status == 409 and "unavailable" in msg)):
                        raise
                t0 = time.monotonic()
                pred = policy.act(obs)
                latency = time.monotonic() - t0
                decision_idx += 1
                _rlog(
                    f"[remote][w{worker_id}][{ep_id}] step={decision_idx} "
                    f"sim_step={obs.get('step_id', '?')} action={_describe_action(pred)} "
                    f"infer={latency * 1000:.0f}ms"
                )
                if pred == "STOP":
                    stop_reason = "model_stop"
                    session.finish("model_stop")
                    break
                if isinstance(pred, list):
                    obs, stopped = run_group(session, frames, obs, pred, latency, key)
                    if stopped:
                        stop_reason = "model_stop"
                        session.finish("model_stop")
                        break
                else:
                    obs, _ = execute(
                        session,
                        frames,
                        obs,
                        pred,
                        inference_id=key,
                        inference_wall_s=latency,
                    )
                if obs and obs.get("done"):
                    stop_reason = "sim_done"

            _rlog(f"[remote][w{worker_id}][{ep_id}] episode ended ({stop_reason}), finalizing ...")
            final_state = session.wait_terminal()
            ep_state = final_state.get("state")
            try:
                rep = run.session_report(session.id)
            except Exception:
                rep = None
            ep_entry: dict[str, Any] = {
                "session_id": session.id,
                "state": ep_state,
                "actions": policy.history,
                "report": rep,
            }
            ep_dir = out_dir / "sessions" / session.id
            ep_dir.mkdir(parents=True, exist_ok=True)
            for artifact in ("video.mp4", "report.html", "summary.json"):
                try:
                    run.download(session.id, artifact, ep_dir / artifact)
                except Exception:
                    pass
            ep_elapsed = time.monotonic() - ep_t0
            with cond:
                in_flight = max(0, in_flight - 1)
                session_completed += 1
                if ep_state in ("failed", "cancelled", "error"):
                    session_failed += 1
                reports.append(ep_entry)
                prog = _progress_str()
                cond.notify_all()
            _rlog(
                f"[remote][w{worker_id}] DONE  ep={ep_id} session={sid} "
                f"state={ep_state} steps={decision_idx} time={_format_duration(ep_elapsed)} | {prog}"
            )
            return stop_reason
        except Exception as exc:
            with cond:
                in_flight = max(0, in_flight - 1)
                cond.notify_all()
            _rlog(f"[remote][w{worker_id}] ERROR ep={ep_id} session={sid}: {exc}", err=True)
            raise

    class _EpisodeGate:
        def __init__(self, stop_ev: threading.Event) -> None:
            self._stop_ev = stop_ev
            self._acquired = False

        def __enter__(self) -> bool:
            nonlocal active_claims
            with cond:
                while True:
                    if interrupted or self._stop_ev.is_set() or session_completed >= args.max_episodes:
                        return False
                    if session_completed + active_claims < args.max_episodes:
                        active_claims += 1
                        self._acquired = True
                        return True
                    cond.wait(timeout=0.5)

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            nonlocal active_claims
            if self._acquired:
                with cond:
                    active_claims = max(0, active_claims - 1)
                    cond.notify_all()
                self._acquired = False

    def _run_client_group(group_idx: int, chunk_lanes: int) -> None:
        nonlocal exhausted
        group_client = run.client if group_idx == 0 else B(api_url)
        group_run = run if group_idx == 0 else group_client.resume_run(run.id, run.token)
        group_run.admission = _EpisodeGate
        try:
            group_run.run_parallel(_handle_session, parallelism=chunk_lanes)
            with cond:
                if session_completed < args.max_episodes and not interrupted:
                    exhausted = True
                cond.notify_all()
        finally:
            if group_idx != 0:
                group_client.close()

    try:
        with ThreadPoolExecutor(max_workers=len(client_chunks)) as pool:
            futs = [pool.submit(_run_client_group, idx, chunk) for idx, chunk in enumerate(client_chunks)]
            for fut in as_completed(futs):
                fut.result()
    except KeyboardInterrupt:
        with cond:
            interrupted = True
            cond.notify_all()
        _rlog("", err=True)
        _rlog("[remote] Interrupted by user (Ctrl+C). Saving partial metrics ...", err=True)
        metrics_path = out_dir / "metrics.json"
        metrics = {
            "run_id": run.id,
            "action_access": "unified",
            "parallelism": args.parallelism,
            "episodes": reports,
        }
        metrics_path.write_text(json.dumps(metrics, indent=2))
        _rlog(f"[remote] Partial metrics saved to {metrics_path} ({len(reports)} episodes recorded)", err=True)
        _rlog(f"[remote] Re-run the same command to auto-resume from {creds_display}", err=True)
        return 130

    latest_st = st
    try:
        latest_st = run.status()
    except Exception:
        pass

    final_state_name = latest_st.get("state", st.get("state", "unknown"))
    final_completed = latest_st.get("completed_episodes")
    final_requested = latest_st.get("requested_episodes")
    is_complete = bool(exhausted or final_state_name in _TERMINAL_RUN_STATES or latest_st.get("complete") is True)
    summary_path: Path | None = None
    if is_complete:
        summary_path = _write_remote_summary(out_dir, run, latest_st)

    metrics_path = out_dir / "metrics.json"
    metrics = {
        "run_id": run.id,
        "action_access": "unified",
        "parallelism": args.parallelism,
        "episodes": reports,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))

    total_elapsed = time.monotonic() - run_t0
    if final_completed is not None and final_requested is not None:
        final_prog = f"{final_completed}/{final_requested}"
    else:
        final_prog = f"{initial_completed + session_completed}"

    with _LOG_LOCK:
        print("=" * 72, flush=True)
        print("XVI NavBench Remote Evaluation Summary", flush=True)
        print(f"  Run ID         : {run.id}", flush=True)
        print(f"  Server State   : {final_state_name}", flush=True)
        print(f"  Completed      : {final_prog}", flush=True)
        print(f"  This Session   : {session_completed} finished ({session_failed} failed/cancelled) in {_format_duration(total_elapsed)}", flush=True)
        print(f"  Metrics Saved  : {metrics_path}", flush=True)
        if summary_path is not None:
            print(f"  Remote Summary : {summary_path}", flush=True)
        print(f"  Credentials    : {creds_display}", flush=True)
        print(f"  Live Results   : {portal_url} (View Previous Results)", flush=True)
        if is_complete:
            print("  Next Step      : Run complete! View metrics and videos in the portal above.", flush=True)
        else:
            print("  Next Step      : Re-run the same command to continue remaining episodes.", flush=True)
        print("=" * 72, flush=True)
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="XVI NavBench random policy example (local & remote)")
    p.add_argument("--mode", choices=("local", "remote"), default="local")
    p.add_argument("--out", default="./runs/random_policy", help="Directory for saved video & metrics")
    p.add_argument(
        "--policy",
        default=None,
        help="Optional custom policy factory in FILE:FACTORY or MODULE:FACTORY format (e.g. ./my_policy.py:create)",
    )
    p.add_argument("--max-steps", type=int, default=_ROUND_SIZE, help="RandomPolicy decisions before STOP (9 per full round)")
    p.add_argument("--seed", type=int, default=None, help="Optional RNG seed")
    local = p.add_argument_group("local mode")
    local.add_argument("--home", default="./XVI-Home10", help="Path to downloaded XVI-Home10 directory")
    local.add_argument("--episode", default="1", help="1-based episode number or exact episode_id")
    local.add_argument("--gpu", type=int, default=0, help="GPU index for simulator")
    local.add_argument("--model-id", default="random-policy-example")
    local.add_argument("--factory", default="create", help="Factory function in this file")
    local.add_argument("--no-video", action="store_true")
    local.add_argument("--no-third-person", action="store_true", help="Skip third-person G1 video rendering")
    local.add_argument("--resume", action="store_true")

    remote = p.add_argument_group("remote mode")
    remote.add_argument(
        "--api-url",
        default=os.environ.get("XVI_API_URL") or "https://eval-api.xvinavbench.xvirobotics.com/api/v1",
    )
    remote.add_argument("--credentials", default=None, help="Path to credentials.json from save_credentials()")
    remote.add_argument("--run-id", default=os.environ.get("XVI_RUN_ID") or None, help="Optional existing run_id to resume with --access-token")
    remote.add_argument("--application-id", default=os.environ.get("XVI_APPLICATION_ID") or None)
    remote.add_argument("--access-token", default=os.environ.get("XVI_ACCESS_TOKEN") or None)
    remote.add_argument(
        "--profile",
        choices=("discrete", "trajectory", "navigation"),
        default=None,
        help=argparse.SUPPRESS,
    )
    remote.add_argument("--max-episodes", type=int, default=1)
    remote.add_argument("--parallelism", type=int, default=36, help="Concurrent remote episode workers (1-48, default: 36)")
    return p.parse_args(argv)


def main() -> int:
    args = _parse_args()
    if args.mode == "local":
        return _run_local(args)
    return _run_remote(args)


if __name__ == "__main__":
    raise SystemExit(main())
