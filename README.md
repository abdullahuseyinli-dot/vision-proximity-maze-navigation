# Vision and Proximity Maze Navigation

[![CI](https://github.com/abdullahuseyinli-dot/vision-proximity-maze-navigation/actions/workflows/ci.yml/badge.svg)](https://github.com/abdullahuseyinli-dot/vision-proximity-maze-navigation/actions/workflows/ci.yml)

A simulator-oriented robot navigation pipeline covering teleoperated data
collection, sonar-assisted map reconstruction, multimodal imitation learning,
offline policy evaluation, and bounded autonomous execution.

![Reconstructed maze](artifacts/maps/labels_cam128_maze_full.png)

## System overview

```text
camera + five proximity readings + odometry
                    │
                    ▼
       teleoperation and labeled capture
                    │
          ┌─────────┴──────────┐
          ▼                    ▼
 single-frame policy     temporal policy
 (Keras/MobileNetV3)   (PyTorch/MobileNetV3 + GRU)
          └─────────┬──────────┘
                    ▼
 probability smoothing and action hysteresis
                    ▼
 proximity, dead-end, stuck, and goal checks
                    ▼
 bounded differential-drive commands and final stop
```

The public release includes both selected checkpoints, evaluation summaries,
confusion matrices, calibration diagnostics, reconstructed maps, and demo
videos. Raw captured frames and labels are excluded.

## Offline evaluation

These results measure agreement with recorded teleoperation actions. They are
**not** end-to-end maze-completion rates.

| Policy | Evaluation unit | Samples | Accuracy | Macro-F1 | ECE |
| --- | --- | ---: | ---: | ---: | ---: |
| Keras single-frame | frame | 4,716 | 0.9799 | 0.9799 | not recorded |
| PyTorch temporal | sequence | 20,457 | **0.9883** | **0.9882** | 0.0355 |

The values are read directly from the tracked JSON and confusion-matrix
artifacts:

- [Keras metrics](artifacts/metrics/keras/metrics.json)
- [PyTorch metrics](artifacts/metrics/pytorch/metrics.json)

![Temporal policy confusion matrix](artifacts/metrics/pytorch/confusion_matrix.png)

## Pipeline components

- **Collection:** keyboard teleoperation at a fixed control rate, synchronized
  RGB/proximity/pose logging, blur filtering, class balancing, and optional
  occupancy-grid SLAM.
- **Mapping:** ray endpoint reconstruction, density maps, edge detection, and
  optional Hough-line extraction in Python or MATLAB.
- **Single-frame policy:** MobileNetV3 image features fused with normalized
  five-channel sonar input; label-aware horizontal flips and class balancing.
- **Temporal policy:** per-frame MobileNetV3 features, sonar embeddings, GRU
  sequence modeling, dropout, AdamW, and early stopping.
- **Runtime filtering:** EMA smoothing, hysteresis, action hold/commit logic,
  proximity-based speed reduction, dead-end/stuck detection, goal debounce,
  operator override, and a fail-safe final motor stop.

## Environment setup

Use one framework environment at a time to keep the dependency surface small:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip

# Keras workflow
python -m pip install -r requirements-common.txt -r requirements-keras.txt

# Or PyTorch workflow
python -m pip install -r requirements-common.txt -r requirements-pytorch.txt
```

The collection and runtime scripts also require a project-local `robot_api.py`
adapter for the simulator interface. That adapter is not present in this public
export. It must provide the `Robot` methods used by the scripts, including
connection, handle resolution, camera/range/pose reads, bounded wheel commands,
and stop.

## Train and evaluate

The raw dataset layout is documented in [`data/README.md`](data/README.md).
With a local capture under `data/teleop/`:

```bash
python scripts/keras/train_single_frame_policy.py \
  --csv data/teleop/labels_cam128_final2.csv \
  --images-root data/teleop/data_cam128_final2 \
  --img-size 128

python scripts/keras/evaluate_single_frame_policy.py \
  --model checkpoints/keras/best.keras \
  --csv data/teleop/labels_cam128_final2.csv \
  --images-root data/teleop/data_cam128_final2 \
  --outdir artifacts/metrics/keras
```

```bash
python scripts/pytorch/train_temporal_policy.py \
  --csv data/teleop/labels_cam128_final2.csv \
  --images-root data/teleop/data_cam128_final2 \
  --amp

python scripts/pytorch/evaluate_temporal_policy.py \
  --model checkpoints/pytorch/best.pt \
  --labelmap checkpoints/pytorch/labelmap.json \
  --norm checkpoints/pytorch/normalization.json \
  --csv data/teleop/labels_cam128_final2.csv \
  --images-root data/teleop/data_cam128_final2 \
  --outdir artifacts/metrics/pytorch \
  --amp
```

Reconstruct the map from a capture log:

```bash
python scripts/mapping/reconstruct_maze_from_csv.py \
  data/teleop/labels_cam128_final2.csv
```

## Runtime safety

Start in simulation or a controlled, bounded arena. Verify the simulator adapter,
sensor ordering, wheel polarity, speed limit, goal region, manual stop, and final
stop before enabling autonomous motion. The policy proposes an action; the
runtime still applies deterministic smoothing, proximity/stuck/dead-end checks,
command bounds, and shutdown handling before motor output.

Offline classification accuracy does not establish collision avoidance or task
completion. Those outcomes require separate episode-level run logs and success
criteria.

## Quality checks

CI compiles every Python entry point and verifies checkpoint metadata, confusion
matrices, metric JSON, README values, and public paths:

```bash
python -m compileall -q scripts tools
python tools/validate_repository.py
```

## Repository layout

```text
.
├── scripts/
│   ├── teleop/                    # Capture and optional SLAM
│   ├── mapping/                   # Python and MATLAB reconstruction
│   ├── keras/                     # Single-frame train/evaluate/runtime
│   └── pytorch/                   # Temporal train/evaluate/runtime
├── checkpoints/
│   ├── keras/
│   └── pytorch/
├── artifacts/
│   ├── maps/
│   ├── metrics/
│   └── media/
├── data/README.md                 # Local dataset contract
└── tools/validate_repository.py
```

## Limitations

- Raw frames, labels, run identities, and split manifests are not public, so the
  training set and split independence cannot be independently reconstructed.
- Adjacent video frames are correlated; frame-level accuracy can overstate
  generalization if capture runs are not separated rigorously.
- The temporal and single-frame evaluations use different units and sample
  counts, so their scores are contextual rather than a controlled architecture
  ablation.
- Only offline action classification metrics are retained. No public
  episode-level success, collision, path-efficiency, or intervention rate is
  available.
- Simulator behavior does not establish safe transfer to physical hardware.

## License

Original source code and documentation are licensed under the [MIT License](LICENSE).
Pretrained components and the derived checkpoints retain applicable upstream terms;
see [the third-party notices](THIRD_PARTY_NOTICES.md).
