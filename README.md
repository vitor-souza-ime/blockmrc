# BlockMRC

**Mobile robot navigation under perception faults in MuJoCo**

BlockMRC estimates how much a goal or obstacle position depends on a short run of detections. It uses that sensitivity to adjust the robot's speed, obstacle clearance and decision to stop at the goal.

[Run in Colab](#run-in-google-colab) · [Run locally](#run-locally) · [Results](#benchmark-results) · [Download archived results](./results.zip)

![BlockMRC in MuJoCo, with a blue mobile robot, a green goal and two cylindrical obstacles](scene.png)

*Illustrative scene at 2.2 s, seed 77. The gray pillar occludes the sensor. The orange cylinder crosses the robot's path.*

## Reproduce the results without running MuJoCo

From the repository root, run the following in a Python environment with pip:

```bash
python -m pip install numpy pandas matplotlib
python extension.py
```

[extension.py](extension.py) runs [analysis.py](analysis.py) and six additional plots. It reads the corrected [results.zip](results.zip) directly and writes 14 PDF charts and a regenerated `contrasts.csv` to `paper/`. The [reference contrasts](contrasts.csv) in the repository root remain unchanged. To analyze a different full run, pass its ZIP or episode CSV as an argument.

```bash
python extension.py path/to/FULL_run.zip
```

[flow.dot](flow.dot) contains the decision diagram. With Graphviz installed, render it using `dot -Tpdf flow.dot -o paper/flow.pdf`.

The archive contains 53,760 episodes with corrected path lengths sampled at 10 Hz. The simulation engine inside the archive matches [main.py](main.py). The earlier archive with zero distances is superseded.

## How it works

A group of consistent false detections can pull the estimated goal away from its true location. BlockMRC checks whether the estimate depends disproportionately on one part of the observation history.

1. Transform each detection into world coordinates using the robot pose at acquisition time.
2. Fit a Gaussian inlier model with a uniform clutter background to the latest 40 available detections per static object.
3. Divide the window into four consecutive blocks. Hold the fitted weights fixed and estimate how far the weighted mean would shift if each block were removed.
4. Use the largest shift to modify arrival and motion decisions. The goal estimate controls the acceptance radius. Both estimates affect speed, and the static obstacle estimate also affects its clearance margin.

```mermaid
flowchart TD
    A[Time-aligned detections] --> B[Fit goal and obstacle mixtures]
    B --> C[Measure influence of four blocks]
    C --> D{Goal within the adjusted arrival region with sufficient confidence?}
    D -->|Yes| E[Declare arrival]
    D -->|No| F[Adjust speed and clearance]
    F --> G[Move for one control cycle]
    G --> A
```

The influence score measures sensitivity in meters. A persistent bias shared by every block can produce a low score even when the estimate is wrong.

## Benchmark results

Eight methods share **6,720 paired scenarios** each. The experiment covers 28 fault and severity settings, two layouts and 120 seeds per setting and layout, for **53,760 simulated episodes**.

| Method | Success ↑ | Collision ↓ | False arrival ↓ | Mean duration |
|:--|--:|--:|--:|--:|
| KF | 82.25% | 6.18% | 12.31% | 6.15 s |
| PDA | 83.76% | 5.55% | 10.37% | 6.27 s |
| Median | 81.98% | 2.63% | 17.17% | 5.67 s |
| MRC | 90.18% | 2.29% | 8.32% | 5.72 s |
| FixedSlow | 90.43% | 1.71% | 8.75% | 7.54 s |
| MotionOnly | 90.57% | **1.58%** | 8.71% | 6.91 s |
| ArrivalOnly | 91.21% | 2.29% | 7.29% | 5.81 s |
| **BlockMRC** | **92.01%** | **1.58%** | **7.20%** | **7.00 s** |

Success requires declaring arrival within 0.30 m of the true goal without prior contact. A collision does not end an episode, so collision and false arrival can overlap. Duration is simulated mission time across all outcomes.

```mermaid
xychart-beta
    title "Episodes with contact out of 6,720 per method"
    x-axis ["KF", "PDA", "Median", "MRC", "FixedSlow", "MotionOnly", "ArrivalOnly", "BlockMRC"]
    y-axis "Episodes" 0 --> 450
    bar [415, 373, 177, 154, 115, 106, 154, 106]
```

Compared with MRC, BlockMRC completed **123 more missions** (6,183 vs. 6,060), recorded **48 fewer collision episodes** (106 vs. 154) and **75 fewer false arrivals** (484 vs. 559). Mean duration increased by 1.29 s.

Across the 5,998 scenarios where both MRC and BlockMRC succeeded, mean distance increased from **6.535 m to 6.587 m** (+0.80%) and mean simulated duration from **5.717 s to 6.986 s** (+22.20%). This comparison excludes premature stops and all other failed missions.

### Where the method helps and where it fails

| Fault regime | MRC successes | BlockMRC successes | Change |
|:--|--:|--:|--:|
| Combined faults | 662 / 720 | 707 / 720 | +45 |
| Bursts of biased detections | 447 / 720 | 480 / 720 | +33 |
| Persistent ghost detections | 444 / 720 | 446 / 720 | +2 |

At the highest ghost severity, BlockMRC completed only 10 of 240 missions versus 13 for MRC. The aggregate improvement does not imply a safety guarantee.

## Run in Google Colab

1. Open [main.py](./main.py), copy the complete source into one Colab code cell and select a CPU runtime.
2. For a quick check, change `MODE = "FULL"` to `MODE = "CHECK"` at the top of the cell.
3. Press **Run** and authorize Google Drive access. The launcher installs missing dependencies and configures offscreen rendering.
4. For the full experiment, set `MODE = "FULL"` and run again. Find the output folder and ZIP under `MyDrive/BlockMRC_Distancia/`.

| Mode | Scenarios | Episodes | Purpose |
|:--|--:|--:|:--|
| CHECK | 20 | 160 | Verify installation, rendering and output |
| PILOT | 224 | 1,792 | Exercise all conditions with four seeds |
| FULL | 6,720 | 53,760 | Reproduce the benchmark |

The default is **FULL** with two workers. Progress includes completed episodes and estimated time remaining. Checkpoints are saved after batches of ten scenarios. To resume, use the same mode, engine code, MuJoCo and NumPy versions, and output location. Avoid running two sessions in the same directory.

## Run locally

The full run used Python 3.13.18 with the numerical package versions in [requirements.txt](requirements.txt). Use Linux with Python and an EGL-capable offscreen rendering setup. The launcher installs Python dependencies into the active environment, including MuJoCo 4.2.0. A dedicated environment keeps these dependencies isolated.

```bash
git clone https://github.com/vitor-souza-ime/blockmrc.git
cd blockmrc
python3 -m venv .venv
source .venv/bin/activate
python main.py
```

Edit `MODE` and `WORKERS` at the top of the file before launching. Local output goes to `results/`. To inspect the archived results without running a simulation:

```bash
python3 -m zipfile -e results.zip archived_results
cat archived_results/means.csv
```

## Output guide

| File | Contents |
|:--|:--|
| `episodes.csv` | One record per fault, level, layout, seed and method |
| `conditions.csv`, `means.csv` | Condition-level and overall summaries |
| `paired.csv` | Episode-level McNemar comparisons with Holm adjustment |
| `distance_audit.csv` | Path-length summaries by method |
| `scene.png`, `scene.csv` | Illustrative simulation frame and robot trajectory from a separate seed |
| `outcomes.png`, `outcomes.pdf` | Outcome charts |
| `environment.json`, `MRC.py` | Runtime metadata and exact simulation engine for that run |
| `chunks/` | Checkpoint files |

### Statistical analysis

The grouped comparisons average the two layouts within each fault, severity and seed. The script resamples these groups within each condition for 10,000 bootstrap replicates (seed 871). It uses two-sided sign flips with Holm adjustment across ten binary contrasts. Estimated differences are BlockMRC minus the reference. The simulator's `paired.csv` is a separate episode-level analysis.

## Experimental scope

- **Layouts:** a static obstacle, or the same scene with an additional crossing obstacle.
- **Faults:** nominal operation plus occlusion, noise, false positives, latency, combined faults, model mismatch, ghosts, clustered outliers and bursts. Each non-nominal regime uses three severity levels.
- **Control:** 10 Hz decisions, 50 Hz physics and a 25 s episode limit. The robot has exact ego pose and synthetic detections. The crossing obstacle uses a separate noisy position sensor.
- **Comparisons:** MRC uses the same mixture estimator without block adaptation. FixedSlow scales its step by 0.75. MotionOnly adapts speed and margin. ArrivalOnly adapts the stopping radius.
- **Statistical interpretation:** both layouts share an underlying realization within each fault, level and seed. For grouped inference, keep both layouts together when resampling. The exported episode-level tests do not account for this dependence.
