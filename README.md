# warehouse-visual-nav
Industrial-style local navigation research prototype, independent of any employer.

## Phase 0: runnable interface baseline
A lightweight 2-D raycast simulator with a differential-drive robot, privileged geometric rollout expert, front-facing synthetic depth strip, and goal-relative state. The goal is a fixed local waypoint; no global planner is implemented yet. The depth strip is not real RGB-D and the expert uses exact obstacle geometry, not a deployed LiDAR planner. SB3's default feature extractor flattens float depth; this is an MLP baseline, not a CNN or DINOv2. Static obstacles only. No safety certification or hardware deployment.

Python 3.10/3.11 recommended. From repository root:
```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m warehouse_nav.run eval --model expert --episodes 10 --seed 10000
python -m warehouse_nav.run collect --episodes 40
python -m warehouse_nav.run bc
python -m warehouse_nav.run eval --model runs/bc --seed 10000
python -m warehouse_nav.run sac --model runs/bc --steps 30000 --output runs/sac_bc
python -m warehouse_nav.run sac --scratch --steps 30000 --output runs/sac_scratch
python -m warehouse_nav.run eval --model runs/sac_bc --seed 10000
python -m warehouse_nav.run eval --model runs/sac_scratch --seed 10000
```
Actions are normalized: v=0.6(a0+1) m/s, omega=1.5*a1 rad/s. Time step 0.1 s. BC trains the SAC actor directly with MSE on deterministic squashed actions; SAC critics start untrained. Episode-level validation split avoids frame leakage. Evaluation seeds differ from collection. Report success, collision, distance, steps, return and path length. Timeouts count as failures. No results claimed before execution. Repeat with multiple training seeds and archive each run (default output paths overwrite).

## Phase 1: Isaac Lab integration (planned)
Pin Isaac Sim/Lab versions after checking GPU/OS compatibility. Build differential-drive articulation and warehouse scene, synchronized RGB/depth and planar LiDAR, odometry, local waypoints from A*. Replace surrogate expert with LiDAR costmap trajectory scoring or ROS 2 Nav2. Preserve normalized action contract; verify wheel radius, track width, units, timestamps and reset behavior. Collect expert rollouts with scene IDs, sensor timestamps, commanded/executed actions and termination reasons. Split by warehouse layout, not frames. Add moving agents and lighting variation. Use CNN depth/RGB baseline, then frozen DINOv2 RGB patch features plus depth encoder; compare equal training budgets. Cache features only for offline BC, not online rollouts. Train SAC with BC initialization vs scratch, evaluate learning curves at equal environment steps and wall time. Add independent safety supervisor using measured stopping distance and sensor health, then uncertainty-based fallback with hysteresis. Evaluate raw policy and supervised system separately. Real deployment requires hardware validation and independent safety review.


## Isaac Lab backend — milestone 1A

The original lightweight CLI is unchanged. With the separately installed Isaac Sim 5.1 / Isaac Lab 2.3 environment active, run from the repository root:

```powershell
python -m scripts.test_warehouse --headless
python -m scripts.test_warehouse
```

The scene uses a centered 30 x 20 m floor, boundary walls and solid rack collision envelopes with 2.5 m inter-row aisles. Rack envelopes are placeholders, not detailed shelf meshes. Robot, sensors, planning and training integration are subsequent milestones. The new code has been syntax checked but not executed in Isaac Sim by the authoring environment.

### Phase 3: Research implementation increment
Extract into existing Phase 1/2 repository. Run from repository root in Isaac venv. Do not collect/train concurrently with other Isaac GPU jobs on a 16 GB GPU.

    python -m scripts.collect_demonstrations --headless --episodes 10 --max-steps 1200
    python -m scripts.train_bc --epochs 2 --horizon 1 --output runs/cnn.pt
    python -m scripts.train_bc --backbone dinov2 --head deterministic --output runs/vit.pt
    python -m scripts.train_bc --backbone dinov2 --head cvae --output runs/cvae.pt
    python -m scripts.train_bc --backbone dinov2 --head flow --output runs/flow.pt
    python -m scripts.train_residual_ppo --headless --checkpoint runs/flow.pt --steps 1024

Collector uses pre-action RGB-D, analytic scan and local waypoint, normalized expert action, pose, simulation time, reward and termination. Completed episodes are keyed by seed; use a new file for changed scene/settings. Interrupted pending groups are ignored and replaced on retry. Train/validation split is episode-based, successful episodes only; no independent test split yet. No real data or dynamic obstacles. Collector deliberately owns timeout and ignores old 500-step truncation. PPO still uses old 500-step environment limit. PPO uses fixed residual scale, frozen base, single environment and SB3 Gaussian residual actor; no adaptive uncertainty or asymmetric critic yet. DINO weights require download. CNN deterministic head uses transformer decoder even for horizon 1; not a pure MLP baseline. Validation uses one stochastic sample per chunk, not closed-loop performance. No claim of novelty or performance. Isaac runtime not tested in build environment.
