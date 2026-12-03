<h1 align="center">RobustFeat-LIVO: Benchmarking Visual Feature Representations for LiDAR-Inertial-Visual Odometry Under Challenging Conditions</h1>

<div align="center">
    <a href="https://ieeexplore.ieee.org/abstract/document/11408136"><img src="https://img.shields.io/badge/-IEEE%20Access-00629B?style=flat-square&logo=ieee&logoColor=white" alt="IEEE Access"></a>
    <a href="https://arxiv.org/abs/2603.18589"><img src="https://img.shields.io/badge/-arXiv-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
    <a href="https://doi.org/10.1109/ACCESS.2026.3667112"><img src="https://img.shields.io/badge/DOI-10.1109%2FACCESS.2026.3667112-blue?style=flat-square" alt="DOI"></a>
</div>

<div align="center">
    <img src="assets/demo.gif" width =80% >
    <p><i>NarrowWide Tracked-01 (×2), same configuration for all methods: in a narrow corridor, FAST-LIVO2 and FAST-LIVO2 (LIO-only) diverge while the XFeat variant follows the ground truth.</i></p>
</div>


## 1. Introduction

This repository is the code of the paper *Benchmarking Visual Feature Representations for LiDAR-Inertial-Visual Odometry Under Challenging Conditions*.
It is built on [FAST-LIVO2](https://github.com/hku-mars/FAST-LIVO2) and replaces its visual front-end with interchangeable feature representations, so that they can be compared inside the same LiDAR-inertial-visual odometry pipeline.

| Method | `feature_type` | Config |
|---|---|---|
| Direct (FAST-LIVO2) | `DIRECT` | `config/features/direct.yaml` |
| ORB | `ORB` | `config/features/orb.yaml` |
| SuperPoint + LightGlue | `LIGHTGLUE` | `config/features/superpoint_lightglue.yaml` |
| SuperPoint + SuperGlue | `SUPERGLUE` | `config/features/superpoint_superglue.yaml` |
| XFeat | `XFEAT` | `config/features/xfeat.yaml` |

- `DIRECT` runs the original FAST-LIVO2 photometric update.
- The feature methods select the map points that enter the same photometric update by descriptor matching with PnP + RANSAC verification.
The LiDAR update and the voxel map settings are the same for every method.


## 2. Environment

### Docker (Recommended)

```bash
mkdir -p ~/catkin_ws/src && cd ~/catkin_ws/src
git clone https://github.com/xuankuzcr/rpg_vikit.git
git clone https://github.com/cocel-postech/RobustFeat-LIVO.git

docker pull eunseon02/robustfeat-livo:1.0
./RobustFeat-LIVO/docker/run_container.sh ~/catkin_ws /path/to/dataset
```

`run_container.sh` creates the container `robustfeat_livo` with the workspace mounted at `/root/catkin_ws` and the dataset at `/data`, and opens a shell in it.

The image contains:

- Ubuntu 20.04, ROS Noetic (OpenCV 4.2, Eigen 3.3.7, PCL 1.10)
- CUDA 12.1, cuDNN 8.9.0
- ONNX Runtime 1.19.2
- [Sophus](https://github.com/strasdat/Sophus) (commit `a621ff`)

The results were obtained in this environment on an Intel Core i9-10900 and an NVIDIA RTX 4090.
## 3. Build

Inside the container:

```bash
cd ~/catkin_ws
catkin_make
source ~/catkin_ws/devel/setup.bash
```

## 4. Model weights

The ONNX models are not stored in this repository. Download `weights.zip` from
[OneDrive](https://postechackr-my.sharepoint.com/:u:/r/personal/eunseon103_postech_ac_kr/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Feunseon103%5Fpostech%5Fac%5Fkr%2FDocuments%2Fweights%2Ezip&parent=%2Fpersonal%2Feunseon103%5Fpostech%5Fac%5Fkr%2FDocuments&share=cQrwHDSATKXcRYkp1nMXVlYlEgUD3u6luzt2O%2DDAGqnCdWw1TA) and extract it into `weights/`:

| File | Used by |
|---|---|
| `xfeat.onnx`, `xfeat_matcher.onnx` | XFeat |
| `superpoint.onnx`, `lightglue.onnx` | SuperPoint + LightGlue |
| `superpoint.onnx`, `superglue.onnx` | SuperPoint + SuperGlue |

The model paths in `config/features/*.yaml` are relative to the package root.

## 5. Run

| Dataset | Sequence | `dataset_cfg` | `camera_cfg` |
|---|---|---|---|
| [SubT-MRS](https://superodometry.com/datasets) | Cave01 | `subtmrs/subtmrs_cave01.yaml` | `subtmrs/camera_subtmrs_cave.yaml` |
| [SubT-MRS](https://superodometry.com/datasets) | Cave02 | `subtmrs/subtmrs_cave02.yaml` | `subtmrs/camera_subtmrs_cave.yaml` |
| [NarrowWide](https://github.com/cocel-postech/NarrowWide) | Tracked-01 | `narrowwide/narrowwide_tracked.yaml` | `narrowwide/camera_narrowwide_tracked.yaml` |
| [NarrowWide](https://github.com/cocel-postech/NarrowWide) | Handheld-B-01 | `narrowwide/narrowwide_handheld_b.yaml` | `narrowwide/camera_narrowwide_handheld_b.yaml` |

All paths are relative to `config/`.

### SubT-MRS

The bags are played as downloaded.

```bash
mkdir -p Log/cave2

roslaunch fast_livo mapping.launch \
    dataset_cfg:=subtmrs/subtmrs_cave02.yaml \
    camera_cfg:=subtmrs/camera_subtmrs_cave.yaml \
    feature_cfg:=features/xfeat.yaml \
    seq_name:=cave2_xfeat rviz:=true

rosbag play --clock --queue=1000000 -d 2 cave02.bag
```

### NarrowWide

The bags store the camera as JPEG (`/camera/image_color/compressed`), while the calibration is given for half resolution.
Convert each bag once; the script decodes the images, resizes them by 0.5 and copies the LiDAR and IMU messages unchanged.
For Tracked-01, the last argument `2` also keeps every second image (30 Hz to 15 Hz):

```bash
python3 scripts/prepare_narrowwide_handheld_b.py tracked-01.bag tracked-01_fastlivo.bag 2
```

Then run on the converted bag:

```bash
mkdir -p Log/tracked01

roslaunch fast_livo mapping.launch \
    dataset_cfg:=narrowwide/narrowwide_tracked.yaml \
    camera_cfg:=narrowwide/camera_narrowwide_tracked.yaml \
    feature_cfg:=features/xfeat.yaml \
    seq_name:=tracked01_xfeat rviz:=true

rosbag play --clock --queue=1000000 -d 2 tracked-01_fastlivo.bag
```

`narrowwide_tracked.yaml` uses `img_point_cov: 10000` and `outlier_threshold: 500` instead of the FAST-LIVO2 defaults (100 and 1000). Its LiDAR, IMU and voxel map values follow GenZ-LIO (`mid70_tracked_01.yaml`).

For Handheld-B-01, convert without the last argument (`python3 scripts/prepare_narrowwide_handheld_b.py handheld-B-01.bag handheld-B-01_fastlivo.bag`) and use `narrowwide/narrowwide_handheld_b.yaml` and `narrowwide/camera_narrowwide_handheld_b.yaml` (`img_point_cov: 1000`, `outlier_threshold: 300`).

To run another method, change `feature_cfg`.
Start a fresh `roscore` for every run, since parameters of the previous feature config would remain.

### Evaluation

The estimated trajectory is written in TUM format to `Log/<dir>/<seq_name>.txt`, e.g. `Log/cave2/cave2_xfeat.txt`.
Compare it with the ground truth of the dataset in TUM format (here `cave02_gt.tum`), for example with [evo](https://github.com/MichaelGrupp/evo):

```bash
evo_ape tum cave02_gt.tum Log/cave2/cave2_xfeat.txt -a
```

## 6. Citation

If you use this code, please cite our paper:

```bibtex
@article{choi2026benchmarking,
  title   = {Benchmarking Visual Feature Representations for LiDAR-Inertial-Visual Odometry Under Challenging Conditions},
  author  = {Choi, Eunseon and Hong, Junwoo and Lee, Daehan and Park, Sanghyun and Jo, Hyunyoung and Kim, Sunyoung and Kang, Changho and Kim, Seongsam and Jung, Yonghan and Park, Jungwook and Koo, Seul and Han, Soohee},
  journal = {IEEE Access},
  volume  = {14},
  pages   = {30186--30199},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3667112}
}
```

This work is built on FAST-LIVO2:

```bibtex
@article{zheng2024fast,
  title   = {FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry},
  author  = {Zheng, Chunran and Xu, Wei and Zou, Zuhao and Hua, Tong and Yuan, Chongjian and He, Dongjiao and Zhou, Bingyang and Liu, Zheng and Lin, Jiarong and Zhu, Fangcheng and Ren, Yunfan and Wang, Rong and Meng, Fanle and Zhang, Fu},
  journal = {IEEE Transactions on Robotics},
  year    = {2024}
}
```

## 7. License

RobustFeat-LIVO is released under the [GNU General Public License v2.0](LICENSE). It is built on [FAST-LIVO2](https://github.com/hku-mars/FAST-LIVO2), which is GPL-2.0 licensed. The ONNX inference code is adapted from [LightGlue-OnnxRunner](https://github.com/letterso/LightGlue-OnnxRunner), and the model weights of [XFeat](https://github.com/verlab/accelerated_features), [SuperPoint](https://github.com/magicleap/SuperPointPretrainedNetwork), [SuperGlue](https://github.com/magicleap/SuperGluePretrainedNetwork) and [LightGlue](https://github.com/cvg/LightGlue) are distributed separately and keep their own licenses; the SuperPoint and SuperGlue weights are for non-commercial research use only.

Copyright (c) 2026 Eunseon Choi, POSTECH.
