# Learning to Pick the Plan: A Learned Trajectory Scorer for Diffusion Planner

CMU 11-785 course project. The project proposal is in [`docs/IDL_Project_proposal.pdf`](docs/IDL_Project_proposal.pdf). The progress report (November 3, 2026) is in [`report/progress_report.pdf`](report/progress_report.pdf). The video presentation deck is in [`report/video_deck/`](report/video_deck/) ([Google Slides](https://docs.google.com/presentation/d/1b40lrRCLr9uU1YmHacAEJkqZb3LAI1UjVDZN1pDXY6Q/edit), [PowerPoint](report/video_deck/learning_to_pick_the_plan.pptx)).

This repository is built on [Diffusion-Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner) (Zheng et al., ICLR 2025), starting from upstream commit `a3a621f`. The upstream README is kept as [`UPSTREAM_README.md`](UPSTREAM_README.md). All credit for the base planner belongs to its authors; this repository is private and for coursework only.

**Project status:** the final learned selector is `ps_safety`, a per-step transformer verifier that picks among 16 Diffusion Planner samples. On the full Test14-hard it scores 76.26 non-reactive and 69.82 reactive (3 seeds), against 75.16 / 68.73 for vanilla Diffusion Planner, and selects in 4.3 ms per step against 30.6 ms for rule-based PDM selection. Results, plan and docs start at [`docs/run_status.md`](docs/run_status.md).

## Demo

Closed-loop nuPlan simulations on Test14-hard, seed 0. Each GIF runs the same scenario three times, with Diffusion Planner's own plan (vanilla), rule-based PDM+SL selection and our learned selector `ps_safety` picking among the same 16 sampled plans. Blue lines are the 16 candidates (darker = higher score from that selector), pink is the plan executed, and a red ring marks a collision. These are hand-picked scenarios where `ps_safety` beats vanilla on all three seeds; across the whole benchmark, `pdm_sl` still leads with reactive agents (averages above and in [`docs/run_status.md`](docs/run_status.md)).

**Crossing traffic** (non-reactive agents). Vanilla and PDM+SL creep into the turn and are hit from the side by a car crossing at 13.5 m/s; `ps_safety` commits earlier and clears the crossing first.

![Crossing traffic: vanilla DP, PDM+SL and ps_safety](assets/demo/a2fc81fb19985d60.gif)

**Unprotected left turn** (reactive agents). Vanilla and PDM+SL turn at 6–7 m/s into a car merging ahead; `ps_safety` takes the turn without contact.

![Left turn: vanilla DP, PDM+SL and ps_safety](assets/demo/067d36d6568657f4.gif)

**Pedestrian crossing** (reactive agents). PDM+SL hits a crossing pedestrian and vanilla passes 0.15 m from one; `ps_safety` stops and waits.

![Pedestrian crossing: vanilla DP, PDM+SL and ps_safety](assets/demo/d417ec1ee7295c5f.gif)

**Dense lane following** (non-reactive agents). Vanilla slows while straddling two lanes and is struck by a car coming up beside it; PDM+SL and `ps_safety` stay in lane.

![Lane following: vanilla DP, PDM+SL and ps_safety](assets/demo/0d3490827eb45df7.gif)

To regenerate: `bash scripts/viz/run_demo_sims.sh` (12 single-scenario simulations with recording selectors, about 15 min on one GPU), then `python scripts/viz/render_demo.py`.

This document describes how to set up the nuPlan workspace, reproduce the midterm baseline (the released Diffusion Planner checkpoint on Test14-hard with non-reactive (NR) and reactive (R) agents, sections 0–6), and reproduce the final results with the learned selector `ps_safety` (section 7).

---

## 0. Requirements

| Requirement | Minimum | Verify with |
|---|---|---|
| Operating system | Ubuntu 22.04, or Windows 11 with WSL2 (Ubuntu 22.04). macOS is not supported. | `lsb_release -a` |
| Memory | 16 GB (32 GB roughly halves simulation time) | `free -g` |
| Free disk space | Size of the maps and test-split archives (listed on the nuPlan download page) plus 30 GB | `df -h ~` |
| GPU | Optional: NVIDIA GPU with ≥ 4 GB memory. Without one, the planner runs on CPU at reduced speed. | `nvidia-smi` |

**WSL2:** store the dataset inside the Linux filesystem (e.g. under `~`), not on a Windows-mounted drive (`/mnt/c`, `/mnt/d`). nuPlan reads its SQLite databases continuously, and access through Windows mounts is an order of magnitude slower. If the system drive lacks space, [relocate the WSL virtual disk](https://learn.microsoft.com/en-us/windows/wsl/disk-space). For GPU support, install the standard Windows NVIDIA driver only; no driver should be installed inside the WSL distribution.

**External storage (native Ubuntu):** if internal disk space is insufficient, use an ext4-formatted external SSD and set the data location in every shell before running any command below:
```bash
export NUPLAN_HOME=/media/$USER/<drive-name>/nuplan
```
If `NUPLAN_HOME` is not set, data is stored under `~/nuplan`.

---

## 1. Clone the repository

```bash
sudo apt-get install -y git tmux
git clone git@github.com:kaushaljadhav512/diffusion-planner-scorer.git
cd diffusion-planner-scorer
```
Repository access must be granted by the owner, under Settings → Collaborators. If no SSH key is configured with GitHub, clone over HTTPS instead: `https://github.com/kaushaljadhav512/diffusion-planner-scorer.git`.

## 2. Install the environment (approx. 30–45 min)

```bash
bash setup/bootstrap.sh
```
The script performs the following steps:
- Installs required system packages (prompts for `sudo` once).
- Installs Miniforge (conda) if conda is not already present.
- Creates the `diffusion_planner` conda environment (Python 3.9).
- Installs nuplan-devkit and tuplan_garage at the commits pinned in `setup/config.env`, and this repository (the `diffusion_planner` package) in editable mode.
- Downloads the Diffusion Planner checkpoint.
- Writes the resolved package versions to `setup/pip-freeze.txt`.

The script is idempotent and can be re-run after a failure. On completion it reports whether CUDA is available and confirms that the checkpoint loads.

Open a new shell after installation. Every subsequent shell requires:
```bash
cd diffusion-planner-scorer
conda activate diffusion_planner
source setup/config.env          # export NUPLAN_HOME first if using external storage
```

## 3. Download the nuPlan data

nuPlan is distributed under Motional's dataset license. **Each user must register individually and accept the license.** Download links are personal and must not be shared.

1. Register at <https://www.nuscenes.org/nuplan#download> and accept the license terms.
2. From the download page, copy the links for these two archives only:
   - **Maps:** `nuplan-maps-v1.1` (or the latest maps release)
   - **Test split:** the nuPlan v1.1 **test** database archive. The train, val and sensor-blob archives are not needed.
3. Save the links to `urls.txt` in the repository root, one per line. This file is excluded from version control. The links expire, so start the download promptly.
4. Run:
   ```bash
   bash setup/download_nuplan.sh urls.txt
   ```
   Interrupted downloads resume when the script is re-run. On completion, the script prints the number of databases per split, and the `test` count must be non-zero. The archives in `$NUPLAN_HOME/downloads` can then be deleted.

## 4. Smoke test (approx. 5–15 min)

```bash
SMOKE=5 bash scripts/run_sim.sh dp test14-hard nr
```
This simulates the first five scenarios and verifies the pipeline end to end.
- The first output line reports the number of parallel simulations (`threads`), which defaults to available RAM ÷ 3 GB, and the number of GPUs detected.
- Record the run time. A full run takes approximately (smoke-test time) × 272 / 5.
- `python scripts/summarize_results.py` should list a `test14-hard_smoke5` row with a closed-loop score (CLS).

## 5. Baseline runs

Each full run covers 272 scenarios and can take several hours on a laptop. Run inside `tmux` so the job continues if the terminal closes:
```bash
tmux new -s sim
bash scripts/run_sim.sh dp test14-hard nr      # Run 1: non-reactive agents
bash scripts/run_sim.sh dp test14-hard r       # Run 2: reactive agents
```
Detach with `Ctrl-b d`, and reattach with `tmux attach -t sim`.

Alternatively, run both configurations in sequence, with per-run log files and a summary at the end:
```bash
PLANNERS=dp SPLITS=test14-hard bash scripts/run_baselines.sh
```

## 6. Report results

```bash
python scripts/summarize_results.py --by-type --csv results/dp_test14hard.csv | tee results/dp_test14hard.txt
git add results/ && git commit -m "Diffusion Planner Test14-hard baseline (NR + R)" && git push
```
The summary lists each score alongside the published values (75.99 NR, 69.22 R) and the difference. Also record the hardware used (CPU, RAM, GPU) and the wall-clock time of each run.

## 7. Final results: best-of-K selection with `ps_safety`

Diffusion Planner samples K = 16 candidate plans per step (initial-noise std 1.5) and a selector picks one. The committed checkpoint `results/verifier/ps_safety/best.pt` is the default for the learned selectors.

**Evaluate** (test split only; each full run is 272 scenarios):
```bash
# ps_safety, the learned selector
K=16 NOISE=1.5 SEED=0 SELECTOR=verifier_ep_cv VERIFIER_RAW=computed VERIFIER_TAG=ps_safety \
  VERIFIER_CKPT=results/verifier/ps_safety/best.pt bash scripts/run_sim.sh dp_k test14-hard nr   # and: r
# rule-based PDM selection (pdm_sl) and vanilla Diffusion Planner (first candidate at noise 0.5), for comparison
K=16 NOISE=1.5 SEED=0 SELECTOR=pdm_sl bash scripts/run_sim.sh dp_k test14-hard nr
K=16 NOISE=0.5 SEED=0 SELECTOR=first  bash scripts/run_sim.sh dp_k test14-hard nr
python scripts/summarize_results.py --split test14-hard
```
Repeat with `SEED=1` and `SEED=2` for the 3-seed means. `scripts/batches/run_scaleout.sh` runs the whole grid. Expected (3 seeds, CLS): `ps_safety` 76.26 NR / 69.82 R, `pdm_sl` 75.90 / 71.95, vanilla 75.16 / 68.73. Selection takes 4.3 ms per step for `ps_safety` and 30.6 ms for `pdm_sl` (`docs/run_status.md`, "Speed: `ps_safety` with fast inference"). The learned selectors run with fast inference by default (encoding reuse, lane pruning and CUDA graph replay, same picks); `VERIFIER_FAST=0` runs the plain path, which selected in 7.7 ms.

**Train** (needs a nuPlan train-split archive under `nuplan-v1.1/trainval/` and a GPU; about 2.5 h for the labels, then the two sidecars on CPU, then 2.3 h of training per seed):
```bash
python scripts/make_train_filter.py                                          # 2,000 training scenarios
SELECTOR=label NOISE=1.5 bash scripts/run_sim.sh dp_k train-labels-2k nr     # 59,760 labelled samples; keep its simulation logs
SIMLOG=$NUPLAN_EXP_ROOT/exp/simulation/closed_loop_nonreactive_agents/dp_k16_label_noise1.5/train-labels-2k/<timestamp>/simulation_log
L=$NUPLAN_HOME/labels
python scripts/make_epcv_sidecar.py --labels $L/train-labels-2k --simlog $SIMLOG --out $L/train-labels-2k-epcv
python scripts/make_step_sidecar.py --labels $L/train-labels-2k --simlog $SIMLOG --out $L/train-labels-2k-step
python -m diffusion_planner.scorer.train --data $L/train-labels-2k --labels cv --split-seed 0 --arch timestep \
  --epochs 30 --step-lane scalars --progress-mode ep_cv --progress-weight 0 \
  --sidecar $L/train-labels-2k-epcv $L/train-labels-2k-step --agg-tau 0.2 --speed-skip-current \
  --step-pos-weight 9.8 5.3 10.8 6.2 --step-weight 1 --step-metrics collision ttc --seed 0 --out runs/ps_safety/seed0
```
How the model works: `docs/verifier_architecture.md`. Labels: `docs/label_report.md`. All results: `docs/run_status.md`.

---

## Troubleshooting

| Symptom | Resolution |
|---|---|
| System becomes unresponsive, process killed, or out-of-memory errors | Reduce parallelism: `THREADS=2 bash scripts/run_sim.sh ...` |
| `CUDA out of memory` | `GPU_FRAC=0.5 THREADS=2 bash scripts/run_sim.sh ...`, or force CPU execution with `CUDA_VISIBLE_DEVICES= bash scripts/run_sim.sh ...` |
| Fewer than 272 scenarios, or zero scenarios found | Test databases are missing or misplaced. They must be in `$NUPLAN_DATA_ROOT/nuplan-v1.1/test/*.db`, and `NUPLAN_HOME` must match the location used for the download. |
| Hydra errors such as `could not find ... scenario_filter` | The environment is inactive or the installation is incomplete. Activate `diffusion_planner` and re-run `bash setup/bootstrap.sh`. |
| Import errors involving `ray` or `numpy` | Report the full error together with `setup/pip-freeze.txt`. |
| HTTP 403 on download | The links have expired. Copy new links from the nuPlan download page. |

## Repository layout

```
diffusion_planner/            Diffusion Planner package (upstream code); diffusion_planner/scorer/ holds the selectors and the learned verifier
checkpoints/                  released Diffusion Planner checkpoint (downloaded by bootstrap; not version-controlled)
setup/config.env              paths and pinned upstream commits (override NUPLAN_HOME via export)
setup/bootstrap.sh            one-time environment installation
setup/download_nuplan.sh      download and arrange nuPlan archives
scripts/run_sim.sh            single closed-loop simulation (planner, split, nr|r|ol), with SELECTOR= for best-of-K selection
scripts/run_baselines.sh      grid of simulations followed by a summary
scripts/summarize_results.py  results table with comparison against published scores
scripts/plot_baseline.py      per-scenario-type CLS figure for the report
scripts/make_*_sidecar.py     label sidecars for verifier training (see docs/label_report.md)
scripts/batches/              batch scripts that launched the reported runs
scripts/diag/                 one-off diagnostics behind the docs (README inside)
scripts/viz/                  demo videos: recording selectors, demo runs, GIF renderer
tests/                        pytest suite (pytest tests/)
docs/                         project docs; start at docs/run_status.md
results/                      committed result tables; results/verifier/ps_safety/ is the final checkpoint
report/                       midterm/final report sources and figures, progress report PDF, video deck (video_deck/)
third_party/                  nuplan-devkit and tuplan_garage (created by bootstrap; not version-controlled)
```

## Known limitation: Diffusion Planner with refinement

The paper's rule-based refinement variant is not included in the public release. The authors used the refinement module from State Transformer 2 ([Diffusion-Planner#14](https://github.com/ZhengYinan-AIR/Diffusion-Planner/issues/14)). The midterm baseline therefore covers only the model without refinement. The rule-based comparison baseline selects among sampled candidates with the PDM-Closed scorer plus nuPlan's speed-limit metric (`pdm_sl`) instead of porting the STR2 refinement module.
