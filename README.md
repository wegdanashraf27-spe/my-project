Shoplifting Detection — Video Classification
Objective

Build a video classification model that distinguishes between normal shopping behavior and shoplifting/theft acts, using temporal deep learning architectures (3D CNN) trained on labeled video clips.

Dataset
Source: DCSASS Dataset (Kaggle)
Category used: Shoplifting only (out of 13 available crime categories)
Structure: Each original surveillance video is split into multiple 1–5 second clips, each labeled 0 (Normal) or 1 (Shoplifting) via Labels/Shoplifting.csv
Dataset stats
Metric	Value
Total clips	896
Normal (0)	741 (82.7%)
Shoplifting (1)	155 (17.3%)
Unique source videos	28
FPS	30 (constant)
Resolution	320×240 (constant)
Clip length range	30–150 frames (1–5 sec)

⚠️ Class imbalance exists (~5:1 Normal:Shoplifting) — handled via weighted CrossEntropyLoss.

Pipeline
1. Frame Sampling

Uniform sampling of T=16 frames per clip using np.linspace, guaranteeing the first and last frame of every clip are included regardless of its original length.

2. Consistent Augmentation

Random augmentation parameters (crop position, horizontal flip, brightness/contrast/saturation) are generated once per video and applied identically across all 16 sampled frames, preserving temporal consistency.

3. Dataset Class

ShopliftingDataset (PyTorch Dataset) returns tensors of shape (T, C, H, W) = (16, 3, 224, 224), normalized with ImageNet mean/std.

4. Train/Val/Test Split

Split at the video level (not clip level) to prevent data leakage — clips from the same source video never appear in more than one split. Stratified by whether the video contains any shoplifting clip.

Split	Videos	Clips	Normal	Shoplifting
Train	20	576	477	99
Val	4	160	147	13
Test	4	160	117	43
5. Model

r3d_18 (3D ResNet, pretrained on Kinetics-400) from torchvision.models.video, with the final FC layer replaced for binary classification.

6. Training
Loss: CrossEntropyLoss with class weights [1.21, 5.82]
Optimizer: Adam, lr=1e-4
Batch size: 8
10 epochs, best model saved by highest validation accuracy
Training Results (in progress)
Epoch	Train Acc	Val Acc	Val Loss
1	70.1%	91.9%	0.489
2	79.7%	91.3%	0.464
3	84.4%	91.9%	0.359
4	90.5%	76.9%	0.650
5	91.2%	91.9%	0.499
6	96.0%	90.6%	0.489
7	96.9%	91.3%	0.458
8	98.4%	91.3%	0.604

⚠️ Note: Training accuracy climbs steadily while validation accuracy plateaus around ~91-92% — a sign of overfitting, likely due to the small dataset size (only 24 training videos). Best model checkpoint currently corresponds to Epoch 1 (first epoch to reach the max validation accuracy).

Remaining Work
 Final evaluation on test set: Accuracy, Precision, Recall, F1-score
