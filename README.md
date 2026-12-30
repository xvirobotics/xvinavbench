<div align="center">

# XVINavBench
## A Comprehensive Real-to-Sim Benchmark for Evaluating Open-World Humanoid Navigation Generalists
[🌐 Website](https://xvinavbench.xvirobotics.com/) |
[🏆 Leaderboard](https://xvinavbench.xvirobotics.com/leaderboard/) |
[🗺️ 120 Scenes](https://xvinavbench.xvirobotics.com/scenes/) |
[📘 Documentation](https://xvinavbench.xvirobotics.com/docs/) |
[🤗 Home10 Dataset](https://huggingface.co/datasets/xvirobotics/xvinavbench_home10) |
[🚀 Submit a Run](https://xvinavbench.xvirobotics.com/eval/)

</div>

https://github.com/user-attachments/assets/6e7c23a4-2728-441b-9329-c28b55fc52dc

---

## 📖 Overview

**XVINavBench** is an open, reproducible real-to-sim evaluation platform for language-guided humanoid navigation across photorealistic scanned indoor and outdoor environments. It pairs **3D Gaussian Splatting (3DGS)** visual rendering with **Unitree G1** physics execution under a single unified protocol supporting both **local development** and **hosted remote evaluation**.

Designed for fairness, scalability, and ease of integration, XVINavBench decouples policy inference from simulation execution. Researchers can develop locally on **XVI-Home10** and evaluate their final policy across all **1,640** official episodes with zero local simulator setup via the hosted HTTPS API.

| Dimension | Specification |
| :--- | :--- |
| **Scanned Scenes** | **120** real-world indoor & outdoor scenes |
| **Official Episodes** | **1,640** standardized evaluation episodes |
| **Task Families** | **7** diverse navigation capabilities |
| **Actions** | [Primitives, paths, grouped actions and STOP](ACTIONS.md) |
| **Sensor Track** | First-person **RGB** (`rgb`, 640×480 fisheye JPEG) |
| **Public Dev Split** | **XVI-Home10** (10 scanned homes on Hugging Face) |

### Task Families & Actions

<table align="center">
  <thead>
    <tr>
      <th align="left">7 Task Families</th>
      <th align="left">Actions in any episode</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>
        • <b>Single-Object</b> — Find and navigate to a named target object<br/>
        • <b>Multi-Object</b> — Visit multiple target objects in one episode<br/>
        • <b>Instruction Following</b> — Execute natural-language step-by-step routes<br/>
        • <b>Backtracking</b> — Recall and return to previously visited locations<br/>
        • <b>Demand Driven</b> — Infer targets from functional user needs<br/>
        • <b>All-Region</b> — Explore and cover all required target regions<br/>
        • <b>Precision Navigation</b> — Reach tight goal regions accurately
      </td>
      <td valign="top">
        • Move forward or backward, turn, and set head pitch.<br/><br/>
        • Track a path in either direction. After turning, request a new observation or continue along the original path.<br/><br/>
        • Group up to nine entries. End with <code>STOP</code> for scoring.
      </td>
    </tr>
  </tbody>
</table>

---

## SDK 0.1.3

`xvinavbench_client 0.1.3` switches the default hosted API endpoint to
`https://eval-api.xvinavbench.xvirobotics.com` (global DCDN dynamic acceleration
for both domestic and overseas clients) and makes `BenchmarkClient()` default to
that URL when omitted. It retains all `0.1.2` optimizations: pre-attaching
`xvi_poll` on polling `GET` routes, reusing `_KeepAlive` connections across
same-origin redirects, enabling `gzip` on `/rgb-frames` and `/events`, and
bounding socket wait timeouts on short polls. Forward and backward motion use
the same controller; see the [action reference](ACTIONS.md) for distances,
angles and examples. Run the installer from the extracted directory to use the
included wheels.

## ✨ Highlights

- 🌍 **120 Photorealistic Real-to-Sim Environments** — Reconstructed with 3D Gaussian Splatting (3DGS) across 11 indoor and outdoor space types (homes, offices, malls, supermarkets, restaurants, streets, parks, clinics, auditoriums, education, and parcel stations), paired with USD collision meshes and occupancy maps.
- 🤖 **Full-Body Humanoid Execution (Unitree G1+)** — Closed-loop **50 Hz** physics execution in Isaac Sim & Isaac Lab with **10 Hz** first-person `640×480` fisheye RGB streaming, 29-DoF joint feedback, and actuated neck pitch (`[-36°, +25°]`).
- 🧭 **Seven Complementary Navigation Capabilities** — **1,640** standardized Prime-1640 episodes spanning *Single-Object*, *Multi-Object*, *Instruction Following*, *Backtracking*, *Demand Driven*, *All-Region*, and *Precision Navigation*.
- **One action interface** lets a policy mix primitives, paths and head pitch in a single episode.
- ⚡ **Zero-Setup Hosted Official Arena** — Prototype locally on **XVI-Home10** (`400` non-overlapping episodes), then subclass `BasePolicy` once to submit against the hosted HTTPS API with `--parallelism 36` concurrency, crash-safe auto-resume, and live web progress/video inspection.
- 📊 **Reproducible Scoring & Live Leaderboard** — Ranked by episode-level `Overall SR` (ties broken by normalized `Score / 100` across `3,115` partial-credit units), with interactive filtering by task family, scene category, and open/closed-source status.

---

## 🛠️ Installation

Clone the repository once and choose one of the two installation options.

```bash
git clone https://github.com/xvirobotics/xvinavbench.git
cd xvinavbench
```

### Full Install (Local Simulation + Remote API)

Use this option if you want to develop and debug locally on **XVI-Home10** with Isaac Sim.

> **Prerequisites:** Isaac Sim 5.1 and Isaac Lab 2.3.2 configured in your local environment (`ISAAC_SIM_PATH` / `ISAACLAB_PATH`).

```bash
bash install.sh
conda activate xvinavbench
```

This creates the `xvinavbench` Python 3.11 conda environment containing `xvinavbench_server`, `xvinavbench_client`, and the Hugging Face CLI (`hf`).

### Client-Only Install (Official Remote Evaluation)

No local GPU simulator or Isaac Sim required — install only the lightweight `xvinavbench_client` SDK:

```bash
bash install.sh --client
conda activate xvinavbench-client
```

See the bundled [action reference](ACTIONS.md) for the policy interface.

---

## ⚡ Quick Start

The bundled [RandomPolicy](ACTIONS.md#randompolicy) uses the same actions locally
and remotely. A full round issues nine decisions, covering forward and backward
motion, left and right turns, head pitch, grouped commands, and six path cases.
It then sends `STOP`. Use `--seed 42` with `python policy.py` to replay the
same requests for a given episode. An early episode end can shorten the round.

### 1. Local Evaluation (`XVI-Home10`)

Download the 10 public scanned homes from Hugging Face, run `doctor` to verify your simulator environment, and execute a 10-episode baseline run with the bundled `RandomPolicy`:

```bash
conda activate xvinavbench
hf download xvirobotics/xvinavbench_home10 --repo-type dataset --local-dir ./XVI-Home10

export ACCEPT_EULA=Y
xvinavbench-server --home ./XVI-Home10 doctor
xvinavbench-server --home ./XVI-Home10 run --policy ./policy.py:create --limit 10 --out ./runs/eval10
```

By default, local runs save **first-person (`playback.mp4`) and third-person (`third_person.mp4`) videos** along with `summary.json`, `results.csv`, and `report.html` under `./runs/eval10`. Pass `--no-third-person` or `--no-video` to `policy.py` when running standalone to skip rendering if desired.

### 2. Official Remote Evaluation (`1,640` Episodes)

1. Request your **Application ID** and **Access Token** on the [Official Evaluation Submission Page](https://xvinavbench.xvirobotics.com/eval/).
2. Export your credentials and run a 1-episode verification against `https://eval-api.xvinavbench.xvirobotics.com/api/v1`:

```bash
conda activate xvinavbench-client
export XVI_API_URL="https://eval-api.xvinavbench.xvirobotics.com/api/v1"
export XVI_APPLICATION_ID="<your_application_id>"
export XVI_ACCESS_TOKEN="<your_access_token>"

python policy.py --mode remote --max-episodes 1 --out ./runs/remote_test
```

---

## 🤖 Build & Submit Your Own Policy

`policy.py` provides an abstract **`BasePolicy`** class (inherited by `RandomPolicy` and `MotionCheck`). Implement only your own subclass in a file such as `my_policy.py` and invoke **`MyPolicy.cli()`** — no `PIL` import or `create()` boilerplate required:

```python
from policy import BasePolicy
from xvinavbench_client import BenchmarkClient as B

class MyPolicy(BasePolicy):
    def reset(self, task: dict) -> None:
        super().reset(task)  # clears self.history, resets self.step, sets self.instruction

    def act(self, obs: dict):
        rgb_jpeg = self.decode_rgb_bytes(obs)  # decode with PIL/cv2 inside your model stack
        self.step += 1

        # Call your model with (rgb_jpeg, self.instruction, obs.get("head"))
        action = "STOP" if self.step >= 20 else B.forward(0.5)  # or B.turn(15), B.path(...)
        self.record_action(action)
        return action

if __name__ == "__main__":
    raise SystemExit(MyPolicy.cli())
```

Run your custom policy locally or across all **1,640** official episodes (defaults to **`--parallelism 36`** concurrent workers with an independent policy instance per episode):

```bash
# Local test on XVI-Home10
python my_policy.py --mode local --home ./XVI-Home10 --episode 1 --out ./runs/my_local

# Official remote evaluation (defaults to --parallelism 36; adjustable 1–48)
python my_policy.py --mode remote --max-episodes 1640 --out ./runs/my_model
```

<details>
  <summary><b>🔁 Crash-Safe Resume & Live Progress Monitoring</b></summary>
  <br />

- **Automatic Resume:** On first run, `policy.py` / `MyPolicy.cli()` saves `<out>/credentials.json` containing your `run_id` and `run_token`. If interrupted or paused, simply **re-run the exact same command** (or pass `--credentials /path/to/credentials.json`): it automatically resumes the same `run_id`, skips completed episodes, and prints the final summary when finished.
- **Keep Credentials Private:** Never commit `credentials.json` or `XVI_ACCESS_TOKEN` to public repositories.
- **Live Web Progress:** Open the [Evaluation page](https://xvinavbench.xvirobotics.com/eval/), scroll to **View Previous Results**, and paste your `XVI_ACCESS_TOKEN` to track live state, completed episode counts, and progressively prepared episode videos, top-down maps, and trajectories.

</details>

---

## Testing the action interface

Run these checks from the repository root. They do not submit evaluation runs.

```bash
# With the client-only installation
python -m unittest discover -s tests -p test_policy_rounds.py -v

# With the full installation
python -m unittest discover -s tests -v
```

## 📂 Repository Layout

```text
.
├── install.sh                                      # Conda environment & wheel installer (--client for remote-only)
├── policy.py                                       # BasePolicy ABC, BasePolicy.cli(), RandomPolicy & MotionCheck
├── ACTIONS.md                                      # Action parameters and examples
├── tests/                                          # Policy, client and local runtime checks
├── dist/
│   ├── xvinavbench_server-0.1.1-py3-none-any.whl   # Local evaluation server package
│   └── xvinavbench_client-0.1.3-py3-none-any.whl   # Evaluation client SDK package
└── LICENSE                                         # Apache-2.0 + NO CLAUDE benchmark code license
```

---

## 📄 License

- Benchmark code in this repository is licensed under the **Apache-2.0 + NO CLAUDE License** (`LicenseRef-Apache-2.0-No-Claude-1.0`; see [`LICENSE`](LICENSE)).
- Datasets and external assets (including `xvinavbench_home10` and Isaac Sim) retain their own respective terms.

## 🖊️ Citation

If you find **XVINavBench** useful for your research, please consider starring this repository and citing:

```bibtex
@misc{xvinavbench2026,
  title  = {XVINavBench: A Comprehensive Real-to-Sim Benchmark for Evaluating Open-World Humanoid Navigation Generalists},
  author = {XVI Robotics},
  year   = {2026},
  url    = {https://github.com/xvirobotics/xvinavbench}
}
```
