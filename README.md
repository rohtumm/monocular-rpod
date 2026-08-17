# monocular-rpod

Monocular spacecraft pose estimation for rendezvous, proximity operations, and docking (RPOD). The goal is to predict the 6-DOF pose of a target satellite from a single camera image using a keypoint-heatmap + Perspective-n-Point (PnP) pipeline trained on SPEED+.

## Data
 
The dataset (`speedplusv2`) and precomputed keypoint maps (`kptsmap/`) are expected to be stored in Google Drive at `MyDrive/monocular-rpod/`, alongside this code, with the following structure:
 
```
monocular-rpod/
├── speedplusv2/
│   ├── synthetic/
│   │   ├── images/              # rendered training images
│   │   ├── train.json           # filename → pose (translation + quaternion) labels
│   │   └── validation.json
│   ├── lightbox/                # real photos, diffuse lighting (used for testing)
│   ├── sunlamp/                 # real photos, harsh direct lighting (used for testing)
│   └── camera.json              # camera intrinsics + distortion coefficients
├── kptsmap/                     # precomputed per-image .npz keypoint files
└── checkpoints/                 # saved model weights (created by train.py)
```

I use a colab notebook in this repo to mount Drive and copy a sampled subset of images to local disk for training/evaluation.

## References

- The keypoint definition, precomputed heatmap generation (`kptsmap/`), and pose estimation methodology are based on the following work from the 2021 SPEED+ challenge:
    - **Repository:** [JotaBravo/spacecraft-uda](https://github.com/JotaBravo/spacecraft-uda)
    - **Paper:** Bravo Pérez-Villar, J. I., Garcia-Martin, A., Bescós, J., & Escudero-Viñolo, M. (2023). *Spacecraft Pose Estimation: Robust 2D and 3D-Structural Losses and Unsupervised Domain Adaptation by Inter-Model Consensus*. IEEE Transactions on Aerospace and Electronic Systems, 59(1), 568–582.
