"""Example random policy for XVI NavBench (local server-client loop & remote API).

This example implements a contract-valid ``RandomPolicy`` that exercises all
allowed SDK action types across an episode, decodes each RGB observation, and
runs either:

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
    python policy.py --mode remote --api-url https://xvinavbench.xvirobotics.com/api/v1 \
        --credentials credentials.json --out ./runs/remote_random --seed 42 --max-steps 9

Environment variables (read by ``create()`` / ``random_policy()``):
    XVI_MAX_STEPS       Maximum decision calls before returning "STOP" (default: 9)
    XVI_RANDOM_SEED     Optional integer RNG seed for reproducible action decks
    XVI_INCLUDE_PLANNER Set to 1 to include ``planner`` actions (default: 0; v3 local
                        server rejects ``kind="planner"`` unless a legacy endpoint is used)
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

# Allowed physical bounds verified against local400 / g1plus_neck / planner contracts.
_HEAD_PITCH_CHOICES_DEG = (-25, -15, 0, 15, 25)  # valid range: [-36, 25] deg
_TURN_CHOICES_DEG = (-45, -30, -15, 15, 30, 45)  # recorded multiples of 5 deg
_FORWARD_CHOICES_M = (0.25, 0.4, 0.5)  # positive <= 1.0 m
_BACKWARD_CHOICES_M = (0.25, 0.4)  # positive <= 1.0 m
# Keep "backward" standalone (it decodes to planner_command, which policy_watchdog rejects in grouped sequences).
_DISCRETE_POOL = ("forward", "left", "right")
_PLANNER_SKILLS = ("idle", "slow_walk", "walk")
_PATH_WAYPOINTS = 8


def _env_int(name: str, default: int | None) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return int(raw)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _build_forward_path(rng: random.Random) -> dict[str, Any]:
    """8 smooth forward waypoints in source_base_yaw frame (initial tangent <= 15 deg)."""
    length = rng.choice((0.4, 0.55, 0.7))
    # Gentle lateral offset so the initial tangent stays well within +-15 deg of +x.
    lateral = rng.uniform(-0.08, 0.08)
    points: list[list[float]] = []
    for i in range(1, _PATH_WAYPOINTS + 1):
        t = i / _PATH_WAYPOINTS
        x = round(length * t, 4)
        y = round(lateral * (t ** 2), 4)
        dy_dx = (2.0 * lateral * t) / max(length, 1e-6)
        yaw = round(math.atan(dy_dx), 4)
        points.append([x, y, yaw])
    return B.path(points)


def _build_reverse_path(rng: random.Random) -> dict[str, Any]:
    """8 smooth backward waypoints in source_base_yaw frame with reverse=True."""
    length = rng.choice((0.35, 0.45, 0.55))
    lateral = rng.uniform(-0.05, 0.05)
    points: list[list[float]] = []
    for i in range(1, _PATH_WAYPOINTS + 1):
        t = i / _PATH_WAYPOINTS
        x = round(-length * t, 4)
        y = round(lateral * (t ** 2), 4)
        points.append([x, y, 0.0])
    return B.path(points, reverse=True)


def _build_discrete_sequence(rng: random.Random) -> list[Any]:
    """Random 2-4 token discrete sequence converted into v3 commands."""
    tokens = [rng.choice(_DISCRETE_POOL) for _ in range(rng.randint(2, 4))]
    if "forward" not in tokens:
        tokens[0] = "forward"
    return B.discrete_sequence(tokens)


def _build_grouped_primitives(rng: random.Random, include_head_pitch: bool = True) -> list[dict[str, Any]]:
    """Grouped primitive sequence executed under one inference_id."""
    cmds = []
    if include_head_pitch:
        cmds.append(B.head_pitch(rng.choice(_HEAD_PITCH_CHOICES_DEG)))
    cmds.append(B.turn(rng.choice(_TURN_CHOICES_DEG)))
    cmds.append(B.forward(rng.choice(_FORWARD_CHOICES_M)))
    return cmds


def _build_planner(rng: random.Random) -> dict[str, Any]:
    """Direct planner command (optional; enable via XVI_INCLUDE_PLANNER=1)."""
    skill = rng.choice(_PLANNER_SKILLS)
    if skill == "idle":
        move = [0.0, 0.0, 0.0]
        face = [1.0, 0.0, 0.0]
    else:
        angle = rng.uniform(-0.4, 0.4)
        move = [round(math.cos(angle), 4), round(math.sin(angle), 4), 0.0]
        face = [1.0, 0.0, 0.0]
    return B.planner(
        skill=skill,
        movement_direction=move,
        facing_direction=face,
        duration_s=round(rng.uniform(0.5, 1.2), 2),
    )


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
            return f"path({len(pts)} pts{rev})"
        if kind == "planner":
            return f"planner({params.get('skill')}, {params.get('duration_s')}s)"
        return f"{kind}"
    return repr(action)


class BasePolicy(ABC):
    """Abstract base class for XVI NavBench policies.

    Subclass this class in your own file (for example ``my_policy.py``),
    override :meth:`reset` (calling ``super().reset(task)``) and :meth:`act`,
    and expose a ``create(action_profile="discrete")`` factory function.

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
        include_planner: bool | None = None,
        action_profile: str = "navigation",
    ) -> None:
        super().__init__(action_profile=action_profile)
        self.max_steps = max_steps if max_steps is not None else (_env_int("XVI_MAX_STEPS", 9) or 9)
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.base_seed = seed if seed is not None else _env_int("XVI_RANDOM_SEED", None)
        self.include_planner = (
            include_planner if include_planner is not None else _env_bool("XVI_INCLUDE_PLANNER", False)
        )
        self.rng = random.Random(self.base_seed)
        self.deck: list[tuple[str, Any]] = []

    def _builders(self) -> list[tuple[str, Any]]:
        builders: list[tuple[str, Any]] = [
            ("forward", lambda r: B.forward(r.choice(_FORWARD_CHOICES_M))),
            ("backward", lambda r: B.backward(r.choice(_BACKWARD_CHOICES_M))),
            ("turn", lambda r: B.turn(r.choice(_TURN_CHOICES_DEG))),
            ("discrete_sequence", _build_discrete_sequence),
            ("grouped_primitives", lambda r, hp=(self.action_profile == "navigation"): _build_grouped_primitives(r, include_head_pitch=hp)),
        ]
        if self.action_profile in ("trajectory", "navigation"):
            builders.extend([
                ("path", _build_forward_path),
                ("path_reverse", _build_reverse_path),
            ])
        if self.action_profile == "navigation":
            builders.append(("head_pitch", lambda r: B.head_pitch(r.choice(_HEAD_PITCH_CHOICES_DEG))))
        if self.include_planner:
            builders.append(("planner", _build_planner))
        return builders

    def reset(self, task: dict[str, Any]) -> None:
        super().reset(task)
        ep_seed = None if self.base_seed is None else (self.base_seed + self.episode_idx - 1)
        self.rng = random.Random(ep_seed)
        # Shuffled deck guarantees every allowed action family is sampled once before repeats.
        self.deck = list(self._builders())
        self.rng.shuffle(self.deck)
        ep_id = task.get("episode_id", self.episode_idx)
        print(
            f"[RandomPolicy] reset episode={ep_id} max_steps={self.max_steps} "
            f"seed={ep_seed} include_planner={self.include_planner} "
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

        if self.deck:
            family, builder = self.deck.pop(0)
        else:
            family, builder = self.rng.choice(self._builders())

        action = builder(self.rng)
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
    env["XVI_INCLUDE_PLANNER"] = "1" if args.include_planner else "0"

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


def _is_group_compatible(commands: list[Any]) -> bool:
    for item in commands:
        if item == "STOP":
            continue
        if not isinstance(item, dict):
            return False
        if item.get("kind") != "primitive" and not (
            item.get("kind") == "path" and len(item.get("parameters", {}).get("points", ())) == 1
        ):
            return False
    return True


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


def _format_action(pred: Any) -> str:
    """Return a compact one-line summary of a policy action."""
    if pred == "STOP":
        return "STOP"
    if isinstance(pred, list):
        shown = ", ".join(_format_action(item) for item in pred[:4])
        if len(pred) > 4:
            shown += ", ..."
        return f"group[{len(pred)}]({shown})"
    if isinstance(pred, dict):
        kind = str(pred.get("kind") or "action")
        params = pred.get("parameters")
        if isinstance(params, dict):
            if kind == "path":
                pts = params.get("points") or []
                return f"path({len(pts)} pts)"
            if kind == "primitive":
                name = str(params.get("primitive") or params.get("name") or params.get("type") or kind)
                rest = {k: v for k, v in params.items() if k not in ("primitive", "name", "type")}
                args_str = ", ".join(f"{k}={v}" for k, v in rest.items())
                return f"{name}({args_str})" if args_str else f"{name}()"
            if kind == "discrete":
                action_name = params.get("action") or params.get("command")
                if action_name is not None:
                    rest = {k: v for k, v in params.items() if k not in ("action", "command")}
                    args_str = ", ".join(f"{k}={v}" for k, v in rest.items())
                    return f"discrete:{action_name}({args_str})" if args_str else f"discrete:{action_name}"
            if params:
                args_str = ", ".join(f"{k}={v}" for k, v in params.items())
                if len(args_str) > 64:
                    args_str = args_str[:61] + "..."
                return f"{kind}({args_str})"
        raw = json.dumps(pred, separators=(",", ":"))
        return raw if len(raw) <= 72 else raw[:69] + "..."
    text = str(pred)
    return text if len(text) <= 72 else text[:69] + "..."


def _results_portal_url(api_url: str) -> str:
    """Return the live web viewer URL matching the target API server."""
    if "xvinavbench.xvirobotics.com" in api_url:
        return "https://xvinavbench.xvirobotics.com/eval/"
    return f"{api_url.rstrip('/')}/eval/"


_TERMINAL_RUN_STATES = ("completed", "cancelled", "failed")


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
        grant_state = (st.get("authorization") or {}).get("state")
        if run_state in _TERMINAL_RUN_STATES or st.get("complete") is True:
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
        if run_state == "paused" or grant_state == "paused":
            _rlog(f"[remote] run_id={run.id} is paused — auto-resuming ...")
            run.resume()
            st = run.status()
            _rlog(
                f"[remote] auto-resumed run_id={run.id} "
                f"(state={st.get('state')}, grant={(st.get('authorization') or {}).get('state')})"
            )
        return api_url, run, st, False, 0

    if not (args.api_url and args.application_id and args.access_token):
        _rlog(
            "Remote mode requires either --credentials FILE (or existing <out>/credentials.json) "
            "or --api-url + --application-id + --access-token.",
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
        auth_state = (app.get("authorization") or {}).get("state")
        if auth_state in _TERMINAL_RUN_STATES or app_state in _TERMINAL_RUN_STATES:
            _rlog(
                f"[remote] run_id={existing_run_id} for application {args.application_id} "
                f"is already finished (state={app_state}, authorization={auth_state})."
            )
            _rlog(f"[remote] view results at {_results_portal_url(api_url)}")
            return api_url, None, app, True, 0
        _rlog(
            f"[remote] application {args.application_id} already has active/paused "
            f"run_id={existing_run_id} (state={app_state}, authorization={auth_state}), "
            f"but no credentials.json was found at {default_creds}. "
            f"Pass --credentials <path/to/credentials.json> (or reuse the original --out directory) to resume it.",
            err=True,
        )
        return api_url, None, app, False, 2

    _rlog(f"[remote] creating approved run (parallelism={args.parallelism}) ...")
    run = client.create_approved_run(
        args.application_id,
        args.access_token,
        parallelism=args.parallelism,
    )
    run.save_credentials(default_creds)
    _rlog(f"[remote] saved run credentials to {default_creds} (keep this file to auto-resume)")
    st = run.status()
    return api_url, run, st, False, 0


def _run_remote(args: argparse.Namespace, default_factory: Any = None) -> int:
    from xvinavbench_client import execute, next_frames, run_group

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    api_url, run, st, already_finished, code = _connect_or_resume_run(args, out_dir)
    if already_finished or code != 0 or run is None:
        return code

    if not 1 <= args.parallelism <= 12:
        raise ValueError("--parallelism must be between 1 and 12")

    profile = args.profile or (st.get("spec") or {}).get("control_profile") or "navigation"
    workers = max(1, min(args.parallelism, max(1, args.max_episodes)))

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
        print(f"  Action Profile : {profile}", flush=True)
        print(f"  Parallelism    : {args.parallelism} (active workers: {workers}, max_episodes: {args.max_episodes})", flush=True)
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
            include_planner=args.include_planner,
            action_profile=profile,
        )

    reports: list[dict[str, Any]] = []
    lock = threading.Lock()
    claimed = 0
    exhausted = False
    session_completed = 0
    session_failed = 0
    in_flight = 0
    interrupted = False
    run_t0 = time.monotonic()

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

    def _run_one_episode(worker_id: int, session: Any) -> dict[str, Any]:
        nonlocal in_flight, session_completed, session_failed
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
            obs = session.start()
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
                    f"sim_step={obs.get('step_id', '?')} action={_format_action(pred)} "
                    f"infer={latency * 1000:.0f}ms"
                )
                if pred == "STOP":
                    stop_reason = "model_stop"
                    session.finish("model_stop")
                    break
                if isinstance(pred, list):
                    if _is_group_compatible(pred):
                        obs, stopped = run_group(session, frames, obs, pred, latency, key)
                        if stopped:
                            stop_reason = "model_stop"
                            session.finish("model_stop")
                            break
                    else:
                        for i, cmd in enumerate(pred):
                            if cmd == "STOP":
                                stop_reason = "model_stop"
                                session.finish("model_stop")
                                obs = None
                                break
                            obs, ok = execute(
                                session,
                                frames,
                                obs,
                                cmd,
                                inference_id=key,
                                decision_remaining=len(pred) - i - 1,
                                **({"inference_wall_s": latency} if i == 0 else {}),
                            )
                            if not ok or not obs or obs.get("done"):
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
            with lock:
                in_flight = max(0, in_flight - 1)
                session_completed += 1
                if ep_state in ("failed", "cancelled", "error"):
                    session_failed += 1
                prog = _progress_str()
            _rlog(
                f"[remote][w{worker_id}] DONE  ep={ep_id} session={sid} "
                f"state={ep_state} steps={decision_idx} time={_format_duration(ep_elapsed)} | {prog}"
            )
            return ep_entry
        except Exception as exc:
            with lock:
                in_flight = max(0, in_flight - 1)
            _rlog(f"[remote][w{worker_id}] ERROR ep={ep_id} session={sid}: {exc}", err=True)
            raise
        finally:
            session.close_heartbeat()

    def _worker_loop(worker_id: int) -> None:
        nonlocal claimed, exhausted
        while True:
            with lock:
                if interrupted or exhausted or claimed >= args.max_episodes:
                    return
                claimed += 1
                prog = _progress_str()
            _rlog(f"[remote][w{worker_id}] requesting next episode ({prog}) ...")
            session = run.next_episode()
            if session is None:
                with lock:
                    exhausted = True
                _rlog(f"[remote][w{worker_id}] queue exhausted — worker done.")
                return
            ep_entry = _run_one_episode(worker_id, session)
            with lock:
                reports.append(ep_entry)

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_worker_loop, wid) for wid in range(1, workers + 1)]
            for fut in as_completed(futs):
                fut.result()
    except KeyboardInterrupt:
        with lock:
            interrupted = True
        _rlog("", err=True)
        _rlog("[remote] Interrupted by user (Ctrl+C). Saving partial metrics ...", err=True)
        metrics_path = out_dir / "metrics.json"
        metrics = {
            "run_id": run.id,
            "action_profile": profile,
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
        "action_profile": profile,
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
    p.add_argument("--max-steps", type=int, default=9, help="Max policy decisions before STOP")
    p.add_argument("--seed", type=int, default=None, help="Optional RNG seed")
    p.add_argument(
        "--include-planner",
        action="store_true",
        help="Include direct planner commands (requires a server accepting kind='planner')",
    )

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
        default=os.environ.get("XVI_API_URL") or "https://xvinavbench.xvirobotics.com/api/v1",
    )
    remote.add_argument("--credentials", default=None, help="Path to credentials.json from save_credentials()")
    remote.add_argument("--application-id", default=os.environ.get("XVI_APPLICATION_ID") or None)
    remote.add_argument("--access-token", default=os.environ.get("XVI_ACCESS_TOKEN") or None)
    remote.add_argument(
        "--profile",
        choices=("discrete", "trajectory", "navigation"),
        default=None,
        help="Override action profile (defaults to run spec control_profile)",
    )
    remote.add_argument("--max-episodes", type=int, default=1)
    remote.add_argument("--parallelism", type=int, default=8, help="Concurrent remote episode workers (1-12, default: 8)")
    return p.parse_args(argv)


def main() -> int:
    args = _parse_args()
    if args.mode == "local":
        return _run_local(args)
    return _run_remote(args)


if __name__ == "__main__":
    raise SystemExit(main())
