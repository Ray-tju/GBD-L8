# GBD-L8

A GB-DInSAR dataset and benchmark for forecasting LOS displacement, velocity, and interferometric coherence.

## Dataset

| Partition | Sites |
| --- | --- |
| Core benchmark | DWQ, HS, LHL, HY, QK, JB, ZD, YC |
| External evaluation | YA, MRK |

The eight core sites contain **27,695 native radar cells**, **11.46 million cell-time observations**, and **1.50 million candidate forecasting windows**. The benchmark uses a **360-minute** observation history and forecasts at **20, 60, and 120 minutes** on the original acquisition timelines.

### Dataset structure

![GBD-L8 radar products, temporal observations, and benchmark targets](display/dataset-overview.png)

**Figure 1.** GBD-L8 organizes radar images and maps, aligned time series, and prediction targets. Event reference times anchor the monitoring intervals used to construct the benchmark.

### Radar observations across sites

![Radar images at T1–T4 for DWQ, HS, LHL, HY, QK, JB, ZD, YC, YA, and MRK](display/radar-observations.png)

**Figure 2.** Each column shows one site at four representative acquisition epochs. Red boxes mark the monitored deformation regions.

### Monitoring environments

![Monitoring scenes across the ten sites, with radar imaging geometry and deployment examples](display/monitoring-environments.png)

**Figure 3.** The scenes cover natural and human-modified slopes. The lower panels illustrate range–azimuth geometry and how radar placement affects viewing coverage.

### From radar products to time series

![Deformation maps, coherence maps, cumulative deformation, monitored regions, and three aligned time series](display/radar-products-and-time-series.png)

**Figure 4.** The site panels show radar images, deformation maps, coherence maps, cumulative deformation, and the monitored regions. Within each site, the three forecast variables are aligned to the native acquisitions.

### Download

The release includes code, processed data, and model weights in `./GBD-L8/`.

| Platform | Download URL | Extraction code |
| --- | --- | --- |
| Google Drive | [Download](https://drive.google.com/file/d/1pf7zc_RCSuUB0BCBRqbdQDB_CHxqdvX5/view?usp=drive_link) | - |
| Baidu Netdisk | [Download](https://pan.baidu.com/s/1JJYJSQtOcsdyCou1bqJxSA?pwd=bp6q) | `bp6q` |

Place the downloaded `data/` directory under `./GBD-L8/` and run the commands from that directory.

```bash
sha256sum -c SHA256SUMS
```

## Environment and installation

Run the commands from the repository root.

```bash
conda create -n gbd-l8 python=3.12 pip -y
conda activate gbd-l8
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==2.3.5 -r requirements.txt
```

## Released checkpoints

Each learning-based method uses one model jointly trained on the eight core sites. [Model weights](data/paper_release/models/)

## Training

Train the four learning-based methods on the eight core sites.

```bash
bash train_test.sh train \
  --device cuda:0 --tcn-device cuda:1 --third-device cuda:2 \
  --output outputs/retrained
```

The maximum is 120 epochs with seed 42. The batch size is 7,000 for PatchTST-Fusion, Time-Aware TCN, and UniSTK-Net, and 2,048 for TCN-PINN. [Training configuration](configs/photo_paper_training.json)

## Evaluation

Commands print the experimental tables from the paper. Results and logs are saved under `./GBD-L8/outputs/`.

### Eight-site benchmark

Recompute Tables 6, 8, and 9 using the released checkpoints and the original test split.

```bash
bash train_test.sh replay-development \
  --device cuda:0 --output outputs/development
```

### External evaluation

Recompute Table 7 over the eligible windows at YA and MRK.

```bash
bash train_test.sh evaluate-unseen \
  --devices cuda:0 \
  --reuse-calibration-from data/paper_release/calibration \
  --output outputs/unseen
```

Table 7 uses the released checkpoints and a fixed prediction correction fitted on the eight core-site validation partitions. YA and MRK are held out from fitting and evaluated zero-shot. [Table 7 results](reference/unseen/sitewise.csv)

### Temporal matching and sampling

Recompute the temporal matching statistics in Table 4 and the sampling comparison in Table 10.

```bash
bash train_test.sh horizon-matching --output outputs/horizon_matching
bash train_test.sh replay-sampling --output outputs/sampling_replay
```

## Quantitative results

**Table 6. Eight-site benchmark.** Mean MAE across sites and horizons. [Overall results](data/paper_release/quantitative/table4_overall.csv)

| Method | Displacement MAE (mm) ↓ | Velocity MAE (mm/min) ↓ | Coherence MAE ↓ |
| --- | ---: | ---: | ---: |
| Persistence | 1.4568 | 0.0378 | 0.0603 |
| Physics-Kinematic | 1.0339 | 0.0324 | 0.0611 |
| Linear-Trend | 0.9494 | 0.0412 | 0.0624 |
| PatchTST-Fusion | 0.4947 | 0.0202 | **0.0439** |
| Time-Aware TCN | 0.3717 | **0.0198** | 0.0458 |
| UniSTK-Net | 0.3187 | 0.0241 | 0.0479 |
| TCN-PINN | **0.2399** | 0.0217 | 0.0496 |

**Table 7. External evaluation at YA and MRK.** Displacement MAE (mm), averaged equally across the three horizons at each site.

| Method | YA ↓ | MRK ↓ |
| --- | ---: | ---: |
| Persistence | 3.24723 | 3.62603 |
| Physics-Kinematic | 1.24316 | 2.23992 |
| Linear-Trend | 1.14015 | 2.14033 |
| PatchTST-Fusion | 1.02953 | 1.90861 |
| Time-Aware TCN | 1.07699 | 1.91001 |
| UniSTK-Net | 1.02513 | 1.90805 |
| TCN-PINN | **0.99862** | **1.84911** |

## Citing this work

If you use GBD-L8, please cite the manuscript.

```bibtex
@unpublished{li_gbdl8,
  title = {{GBD-L8}: A Large-Scale Multi-Site {GB-DInSAR} Dataset and Benchmark for Landslide Deformation Prediction},
  author = {Li, Lei and Huang, Pingping and Tan, Weixian and Wang, Haiyang},
  note = {Manuscript}
}
```

## License

The manuscript describes the GBD-L8 data and benchmark under the **GBD-L8 Research-Only Data and Benchmark License**. Follow the terms accompanying the data distribution.
