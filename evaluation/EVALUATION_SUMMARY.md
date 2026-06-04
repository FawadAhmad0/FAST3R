# Fast3R Multi-View Trajectory Evaluation Summary

## Dataset: OmniSLAM Sequence 0

| Views | Poses | ATE RMSE (m) | ATE Mean (m) | ATE Max (m) | Scale | RPE Trans (m) | RPE Rot (deg) |
|-------|-------|--------------|--------------|-------------|-------|---------------|---------------|
| Back (1 view) | 236 | **2.27** | 1.94 | 4.25 | 19.39 | 0.092 | 3.17 |
| Back+Bottom (2 views) | 472 | **2.24** | **1.91** | **4.13** | **19.55** | **0.094** | **4.79** |
| Back+Bottom+Front (3 views) | 236 | **2.13** | 1.85 | 4.17 | 19.90 | 0.096 | 7.58 |
| Back+Bottom+Front+Right (4 views) | 236 | 2.21 | 1.89 | 4.05 | 19.00 | 0.092 | 3.42 |
| Back+Bottom+Front+Right+Left (5 views) | 236 | 2.28 | 1.94 | 6.23 | 19.58 | 0.093 | 5.51 |
| Back+Bottom+Front+Right+Left+Top (6 views) | 236 | 2.48 | 2.15 | 4.96 | 21.48 | 0.093 | 4.43 |

---

## Key Metrics Explained

| Metric | Description |
|--------|-------------|
| **ATE RMSE** | Absolute Trajectory Error - Root Mean Square Error after Sim(3) alignment |
| **ATE Mean** | Average position error in meters |
| **ATE Max** | Maximum position error in meters |
| **Scale** | Scale factor between estimated and ground truth trajectory |
| **RPE Trans** | Relative Pose Error - Translation RMSE per frame |
| **RPE Rot** | Relative Pose Error - Rotation RMSE in degrees per frame |

---

## Analysis

| Finding | Observation |
|---------|-------------|
| **Best ATE** | 3 views (Back+Bottom+Front) with 2.13m RMSE |
| **Best RPE Trans** | 1 view (Back only) with 0.092m |
| **Best RPE Rot** | 1 view (Back only) with 3.17° |
| **Worst Result** | 2 views (Back+Bottom) - likely misalignment between camera views |

### Notes
- Single view (Back) provides stable baseline performance
- Adding more views doesn't always improve accuracy
- 2-view combination shows significant degradation, possibly due to large viewpoint difference
- 3-view combination achieves the best overall ATE
