<div align="center">

# XVINavBench

## A Comprehensive Real-to-Sim Benchmark for Evaluating Open-World Humanoid Navigation Generalists

<br />

[🌐 Website](https://xvinavbench.xvirobotics.com/) |
[🏆 Leaderboard](https://xvinavbench.xvirobotics.com/leaderboard/) |
[🗺️ 120 Scenes](https://xvinavbench.xvirobotics.com/scenes/) |
[📘 Documentation](https://xvinavbench.xvirobotics.com/docs/) |
[🤗 Home10 Dataset](https://huggingface.co/datasets/xvirobotics/xvinavbench_home10) |
[🚀 Submit a Run](https://xvinavbench.xvirobotics.com/eval/)

</div>

https://github.com/user-attachments/assets/a79adfdc-5c83-41e2-8835-e36477dd4f2f

---

## 📖 Overview

**XVINavBench** is an open, reproducible real-to-sim evaluation platform for language-guided humanoid navigation across photorealistic scanned indoor and outdoor environments. It pairs **3D Gaussian Splatting (3DGS)** visual rendering with **Unitree G1** physics execution under a single unified protocol supporting both **local development** and **hosted remote evaluation**.

Designed for fairness, scalability, and ease of integration, XVINavBench decouples policy inference from simulation execution. Researchers can develop locally on **XVI-Home10** and evaluate their final policy across all **1,640** official episodes with zero local simulator setup via the hosted HTTPS API.

| Dimension | Specification |
| :--- | :--- |
| **Scanned Scenes** | **120** real-world indoor & outdoor scenes |
| **Official Episodes** | **1,640** standardized evaluation episodes |
| **Task Families** | **7** diverse navigation capabilities |
| **Action Profiles** | **3** standardized control interfaces (`discrete`, `trajectory`, `navigation`) |
| **Sensor Track** | First-person **RGB** (`rgb`, 640×480 fisheye JPEG) |
| **Public Dev Split** | **XVI-Home10** (10 scanned homes on Hugging Face) |

### Task Families & Action Profiles

<table align="center">
  <thead>
    <tr>
      <th align="left">7 Task Families</th>
      <th align="left">3 Action Profiles</th>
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
        • <b>Precise Navigation</b> — Reach tight goal regions accurately
      </td>
      <td valign="top">
        • <b><code>discrete</code></b> — Discrete movement primitives (forward, backward, turn, grouped sequences)<br/><br/>
        • <b><code>trajectory</code></b> — Discrete primitives plus smooth SE(2) root waypoint paths (<code>path</code> / <code>reverse=True</code>)<br/><br/>
        • <b><code>navigation</code></b> — Full trajectory control plus actuated head pitch (<code>head_pitch</code> in <code>[-36°, +25°]</code>)
      </td>
    </tr>
  </tbody>
</table>

---

## 🚀 What's New

- **\[2026.12.25\]** We published the xvinavbench-v0.1.0

---

## ✨ Highlights

- 🌍 **120 Photorealistic Real-to-Sim Environments** — Reconstructed with 3D Gaussian Splatting (3DGS) across 11 indoor and outdoor space types (homes, offices, malls, supermarkets, restaurants, streets, parks, clinics, auditoriums, education, and parcel stations), paired with USD collision meshes and occupancy maps.
- 🤖 **Full-Body Humanoid Execution (Unitree G1+)** — Closed-loop **50 Hz** physics execution in Isaac Sim & Isaac Lab with **10 Hz** first-person `640×480` fisheye RGB streaming, 29-DoF joint feedback, and actuated neck pitch (`[-36°, +25°]`).
- 🧭 **Seven Complementary Navigation Capabilities** — **1,640** standardized Prime-1640 episodes spanning *Single-Object*, *Multi-Object*, *Instruction Following*, *Backtracking*, *Demand Driven*, *All-Region*, and *Precision Navigation*.
- 🎛️ **Unified Multi-Level Action Interfaces** — One protocol supporting `discrete` movement primitives (including grouped sequences), `trajectory` SE(2) root waypoint paths, and full `navigation` control with head pitch and explicit `STOP`.
- ⚡ **Zero-Setup Hosted Official Arena** — Prototype locally on **XVI-Home10** (`400` non-overlapping episodes), then subclass `BasePolicy` once to submit against the hosted HTTPS API with `--parallelism 8` concurrency, crash-safe auto-resume, and live web progress/video inspection.
- 📊 **Reproducible Scoring & Live Leaderboard** — Ranked by episode-level `Overall SR` (ties broken by normalized `Score / 100` across `3,115` partial-credit units), with interactive filtering by task family, scene category, and open/closed-source status.

---

## 🛠️ Installation

### Full Install (Local Simulation + Remote API)

Use this option if you want to develop and debug locally on **XVI-Home10** with Isaac Sim.

> **Prerequisites:** Isaac Sim 5.1 and Isaac Lab 2.3.2 configured in your local environment (`ISAAC_SIM_PATH` / `ISAACLAB_PATH`).

```bash
git clone https://github.com/xvirobotics/xvinavbench.git && cd xvinavbench && bash install.sh
conda activate xvinavbench
```

This creates the `xvinavbench` Python 3.11 conda environment containing `xvinavbench_server`, `xvinavbench_client`, and the Hugging Face CLI (`hf`).

### Client-Only Install (Official Remote Evaluation)

No local GPU simulator or Isaac Sim required — install only the lightweight `xvinavbench_client` SDK:

```bash
git clone https://github.com/xvirobotics/xvinavbench.git && cd xvinavbench && bash install.sh --client
conda activate xvinavbench-client
```

For detailed guides, observation/action schemas, and metrics definitions, see the [full documentation](https://xvinavbench.xvirobotics.com/docs/).

---

## ⚡ Quick Start

### 1. Local Evaluation (`XVI-Home10`)

Download the 10 public scanned homes from Hugging Face, run `doctor` to verify your simulator environment, and execute a 10-episode baseline run with the bundled `RandomPolicy`:

```bash
conda activate xvinavbench
hf download xvirobotics/xvinavbench_home10 --repo-type dataset --local-dir ./XVI-Home10

export ACCEPT_EULA=Y
xvinavbench-server --home ./XVI-Home10 doctor
xvinavbench-server --home ./XVI-Home10 run --policy ./policy.py:create --limit 10 --out ./runs/eval10
```

By default, local runs save **both first-person and third-person (`third_person.mp4`) videos** along with `summary.json`, `results.csv`, and `report.html` under `./runs/eval10`. Pass `--no-third-person` or `--no-video` to `policy.py` when running standalone to skip rendering if desired.

### 2. Official Remote Evaluation (`1,640` Episodes)

1. Request your **Application ID** and **Access Token** on the [Official Evaluation Submission Page](https://xvinavbench.xvirobotics.com/eval/).
2. Export your credentials and run a 1-episode verification against `https://xvinavbench.xvirobotics.com/api/v1`:

```bash
conda activate xvinavbench-client
export XVI_API_URL="https://xvinavbench.xvirobotics.com/api/v1"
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

        # Call your model with (rgb_jpeg, self.instruction, obs["head"], obs["joints"])
        action = "STOP" if self.step >= 20 else B.forward(0.5)  # or B.turn(15), B.path(...)
        self.record_action(action)
        return action

if __name__ == "__main__":
    raise SystemExit(MyPolicy.cli())
```

Run your custom policy locally or across all **1,640** official episodes (defaults to **`--parallelism 8`** concurrent workers with an independent policy instance per episode):

```bash
# Local test on XVI-Home10
python my_policy.py --mode local --home ./XVI-Home10 --episode 1 --out ./runs/my_local

# Official remote evaluation (defaults to --parallelism 8; adjustable 1–12)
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

## 📂 Repository Layout

```text
.
├── install.sh                                      # Conda environment & wheel installer (--client for remote-only)
├── policy.py                                       # BasePolicy ABC, BasePolicy.cli(), RandomPolicy & MotionCheck
├── dist/
│   ├── xvinavbench_server-0.1.0-py3-none-any.whl   # Local evaluation server package
│   └── xvinavbench_client-0.1.0-py3-none-any.whl   # Evaluation client SDK package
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
