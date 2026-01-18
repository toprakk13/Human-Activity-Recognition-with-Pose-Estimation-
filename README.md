# Human-Activity-Recognition-with-Pose-Estimation-
This project is a hybrid artificial intelligence system that detects and classifies human activities (Human Activity Recognition – HAR) from video data. It combines MediaPipe for pose estimation with both Time-Series SVM and PyTorch CNN models for classification.

Project Features

The project provides an end-to-end pipeline, transforming raw video input into meaningful activity classification:
	•	Skeleton Analysis:
Body joint keypoints are extracted in real time using MediaPipe Pose.
	•	Format Conversion:
Extracted pose data is standardized by converting it into the widely used OpenPose BODY_25 format.
	•	Dual-Model Architecture:
	•	SVM (tslearn): Time-Series SVC, effective for small datasets.
	•	CNN (PyTorch): A 3-layer Convolutional Neural Network designed for complex and large-scale datasets.
	•	Apple Silicon Support:
The code is optimized to leverage GPU acceleration (mps device) on Mac devices.

Technical Architecture

1. Data Preprocessing

Video frames are processed to extract (x, y) coordinates for each frame. MediaPipe’s 33-keypoint output is reduced to the 25-keypoint OpenPose format using map_mediapipe_to_openpose25.

2. CNN Architecture (PyTorch)

A customized architecture is designed to process time-series data using flattened 1D inputs:
	•	Input: (Batch, Features, Sequence)
	•	Layers: 3 × [Conv1d → BatchNorm → ReLU → MaxPool]
	•	Classifier: Fully Connected Layer → Softmax
	•	Optimizer: Adam (lr = 0.001)
