# Local capture contract

Raw camera frames and teleoperation labels are not included in the public
repository. Store local captures under this ignored layout:

```text
data/teleop/
├── labels_cam128_final2.csv
├── data_cam128_final2/
│   ├── forward/
│   ├── left/
│   └── right/
├── goal_pose.json                  # optional
├── map_slam.npz                    # optional
└── map_slam.png                    # optional
```

The labels CSV uses one row per captured command. The core fields are:

| Field group | Columns |
| --- | --- |
| Identity | `t`, `relpath`, `action`, `source` |
| Command | `vl`, `vr` |
| Pose | `x`, `y`, `theta` |
| Raw ranges | `r_front_raw`, `r_fl_raw`, `r_fr_raw`, `r_left_raw`, `r_right_raw` |
| Filtered ranges | matching `*_kf` columns |
| Optional prediction | `pred_forward`, `pred_left`, `pred_right` |

`relpath` should be relative to `data_cam128_final2/`, and `action` must be
one of `forward`, `left`, or `right`. Preserve run boundaries and timestamps
when creating train/validation partitions; adjacent frames are strongly
correlated.
