<div align="center">

# RoadSense

### Automated Road Surface Anomaly Detection and Pixel-Level Instance Segmentation Using YOLO11

[![Python](https://img.shields.io/badge/Python-3.13.18-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2Bcu130-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics YOLO11](https://img.shields.io/badge/YOLO11-yolo11l--seg-0052CC?style=flat-square)](https://docs.ultralytics.com/)
[![Gradio](https://img.shields.io/badge/Gradio-Web%20Interface-FF7C00?style=flat-square&logo=gradio&logoColor=white)](https://www.gradio.app/)
[![Compute](https://img.shields.io/badge/GPU-NVIDIA%20Tesla%20T4-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://colab.research.google.com/)

**Intelligent Road Damage Detection, Segmentation, and Quantitative Surface-Coverage Telemetry**

[Overview](#abstract) | [Architecture](#system-architecture--end-to-end-pipeline) | [Dataset](#dataset-specification--augmentation-strategy) | [Model & Training](#model-architecture--training-configuration) | [Results](#experimental-results--training-dynamics) | [Demo](#application-interface--live-demonstration) | [Team](#project-team--contributions)

</div>

---

## Project Metadata

| Attribute | Details |
| :--- | :--- |
| **Project Title** | **RoadSense** — Intelligent Road Damage Detection & Segmentation System |
| **Repository URL** | [https://github.com/aksharkt/RoadSense](https://github.com/aksharkt/RoadSense) |
| **Core Framework** | Python, PyTorch, Ultralytics YOLO11 (`yolo11l-seg`), OpenCV, Gradio |
| **Compute Environment** | Google Colaboratory (NVIDIA Tesla T4 GPU, 14,913 MiB VRAM) |

---

## Abstract

Urban and highway transport networks experience continuous structural wear caused by heavy axle loads, moisture infiltration, thermal cycling, and sub-base erosion. Traditional road inspection depends heavily on manual visual patrols or specialized laser-profiling vans, both of which suffer from high operational costs, subjective severity scoring, and slow reporting turnaround.

**RoadSense** addresses this bottleneck through an end-to-end computer vision pipeline built around instance segmentation. Rather than drawing coarse rectangular bounding boxes that fail to reflect the irregular geometry of pavement deterioration, RoadSense employs the **YOLO11 Large Segmentation (`yolo11l-seg`)** architecture to isolate exact pixel boundaries of **potholes** and **road cracks**. The model is trained on a curated Roboflow dataset comprising **4,101 training images** and **386 validation images** with geometric and photometric augmentations, and is served through an interactive **Gradio** web interface. Beyond visual mask overlays, the inference engine computes actionable road-health telemetry—including total defect count, class-wise distribution, average detection confidence, and estimated percentage of damaged pavement area—demonstrated live on real-world road imagery.

---

## Problem Statement & Motivation

### Context
Unmonitored surface defects directly compromise vehicle suspension integrity, increase braking distances, and escalate minor longitudinal cracks into hazardous deep potholes when water penetrates the asphalt binder. Municipal maintenance teams frequently lack timely, quantitative data indicating *where* pavement degradation is occurring and *how severe* the surface loss has become.

### Limitations of Conventional Approaches
1. **Manual Surveying:** Labor-intensive, exposes field engineers to live traffic hazards, and yields inconsistent severity assessments across inspectors.
2. **Object-Detection-Only Systems:** Standard bounding-box detectors estimate damage using rectangular enclosures. Because road cracks are thin and branching while potholes are amorphous, bounding boxes significantly overestimate damaged surface area.
3. **Lack of Accessible Diagnostics:** Many academic vision prototypes remain confined to command-line scripts without a user-facing interface for threshold tuning or automated severity summarization.

### Proposed Solution & Objectives
RoadSense unifies pixel-accurate **instance segmentation** with a browser-based **diagnostic dashboard**, enabling reviewers to upload standard road photographs, tune Confidence and Intersection-over-Union (IoU) thresholds in real time, and immediately receive annotated masks alongside quantitative surface-coverage metrics.

- **Dataset Engineering:** Acquire, organize, and prepare a multi-split road surface dataset containing annotated polygons for road potholes and cracks.
- **High-Precision Segmentation:** Fine-tune a deep instance segmentation backbone (`yolo11l-seg`) capable of separating irregular pavement defects from shadows, lane markings, and wet reflections.
- **Quantitative Damage Estimation:** Convert raw predicted segmentation tensors into a human-interpretable percentage of total image area affected by structural damage.
- **Interactive Deployment:** Build a responsive Gradio web application (evolving from a functional prototype UI into the dark-themed **RoadSense AI** Blocks interface) with live inference controls and structured Markdown reporting.

---

## System Architecture & End-to-End Pipeline

The RoadSense pipeline is organized into four sequential stages, executed inside `RoadSense_Model.ipynb` and deployed via a Gradio runtime:

```mermaid
flowchart TD
    subgraph S1["01 - Data Ingestion & Preparation"]
        A1["Roboflow SDK (v1.7.5)"] --> A2["YOLOv8 Polygon Format"]
        A2 --> A3["Local Workspace<br/>4,101 Train, 386 Valid, Test Split, nc = 2"]
    end

    subgraph S2["02 - Model Training & Augmentation"]
        B1["YOLO11l-seg (27.6M Params, 132.8 GFLOPs)<br/>AdamW + AMP on Tesla T4 GPU"] --> B2["Geometric & HSV Augmentations<br/>+ Albumentations Filters"]
        B2 --> B3["Export best.pt Checkpoint"]
    end

    subgraph S3["03 - Inference & Area Quantification"]
        C1["RGB to BGR Conversion"] --> C2["model.predict(conf, iou, imgsz=640)"]
        C2 --> C3["Union of Binary Masks (&gt; 0.5)<br/>Surface Damage Area (%) &amp; Confidence"]
    end

    subgraph S4["04 - Interactive Gradio Interface"]
        D1["Inputs: Image Upload, Webcam, or Clipboard<br/>+ Confidence &amp; IoU Sliders"] --> D2["Outputs: Annotated Mask Overlay<br/>+ Structured Markdown Damage Report"]
    end

    A3 --> B1
    B3 --> C1
    C3 --> D1
```

---

## Dataset Specification & Augmentation Strategy

### Dataset Source & Partitioning
The project utilizes **version 6** of the `road-potholes-and-cracks-jmxtp` dataset hosted on Roboflow (workspace: `smark-z7pr6`), downloaded in YOLOv8 segmentation format and mapped locally to `Road_Patches_Cracks_Segmentation_Datasets`. Ultralytics label scanning verified full dataset integrity with **zero corrupted annotation files**:

| Split | Total Images | Background (Negative) Samples | Labeled Instances | Corrupt Files |
| :--- | :---: | :---: | :--- | :---: |
| **Training** | 4,101 | 24 | Multi-instance polygons | 0 |
| **Validation** | 386 | 1 | 921 | 0 |
| **Test** | Retained separately | — | Held out for visual evaluation | — |

Including background road images (24 in training, 1 in validation) trains the network to suppress false positives on clean asphalt, manhole covers, and painted road markings across `nc = 2` target classes (**potholes** and **cracks**).

### Data Augmentation Pipeline
To generalize across varying dashcam, smartphone, and roadside camera angles, lighting conditions, and weather artifacts, training applies two layers of augmentation:

1. **Native YOLO Geometric & Color-Space Transforms:**
   - **Rotation (`degrees=10`):** ±10° camera tilt simulation.
   - **Translation (`translate=0.1`):** ±10% spatial shift.
   - **Scale (`scale=0.5`):** Random zooming between `0.5×` and `1.5×` for close-up and distant defects.
   - **Shear (`shear=2.0`) & Perspective (`perspective=0.001`):** Simulates oblique roadside camera viewpoints.
   - **Flipping (`flipud=0.5`, `fliplr=0.5`):** 50% probability of vertical and horizontal mirroring.
   - **HSV Jitter (`hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`):** Accounts for overcast shadows, harsh sunlight glare, and wet pavement contrast.
   - **Mosaic (`mosaic=1.0`, `close_mosaic=10`) & Erasing (`erasing=0.4`):** Combines four training images in early epochs and disables mosaic for the final 10 epochs to refine exact mask boundaries.
2. **Albumentations Filters (Triggered at `p=0.01`):**
   - `Blur` and `MedianBlur` (`blur_limit=(3, 7)`) for motion blur resilience.
   - `ToGray` for luminance-only structural invariance.
   - `CLAHE` (`clip_limit=(1.0, 4.0)`) for local contrast enhancement in shadowed potholes.

---

## Model Architecture & Training Configuration

### Network Specification (`yolo11l-seg`)
RoadSense adopts the **Large** variant of the YOLO11 segmentation family (`yolo11l-seg.pt`) to balance fine-grained crack boundary recall with fast GPU inference:

- **Total Layers:** 379
- **Trainable Parameters:** 27,618,230 (`27,618,214` gradients)
- **Computational Complexity:** 132.8 GFLOPs
- **Backbone:** `Conv` downsampling blocks paired with `C3k2` feature-extraction modules, followed by `SPPF` (Spatial Pyramid Pooling - Fast) and `C2PSA` (Cross-Stage Partial with Spatial Attention) to preserve slender crack continuity across multi-scale receptive fields.
- **Neck & Segmentation Head:** Feature Pyramid Network (FPN/PAN) upsampling and concatenation feeding the `Segment` head (`[2, 32, 256, 16, None, [256, 512, 512]]`), predicting 32 prototype masks alongside bounding-box coordinates (`dfl=1.5`) and class probabilities (`nc=2`).
- **Transfer Learning:** **1,071 / 1,077** parameter tensors transferred from COCO-pretrained weights; classification and mask projection layers were adapted to `nc=2` with `model.23.dfl.conv.weight` frozen.

### Training Hyperparameters & Hardware Profile

| Parameter | Configured Value | Notes |
| :--- | :--- | :--- |
| **Input Resolution (`imgsz`)** | `640 × 640` | Standardized square input tensor |
| **Epochs** | `50` | Early stopping enabled (`patience=20`) |
| **Batch Size** | `8` | Peak GPU memory ~6.07 GB – 6.25 GB |
| **Optimizer** | `AdamW` (`lr=0.001667`, `momentum=0.9`) | Auto-selected by Ultralytics (`optimizer=auto`) |
| **Precision Mode** | AMP (`amp=True`) | Automatic Mixed Precision on Tesla T4 |
| **Software Stack** | Python `3.13.18`, PyTorch `2.14.1+cu130`, Ultralytics `8.4.233` | Executed on `CUDA:0` (Tesla T4, 14,913 MiB) |
| **Checkpoint Strategy** | `save=True`, `save_period=-1`, `val=True` | Retains best validation weight (`best.pt`) |

After training completion, optimal weights (`runs/segment/Road_Patches_Cracks_Segmentation_Datasets_yolo11l/weights/best.pt`) were backed up persistently to Google Drive (`/content/drive/MyDrive/best.pt`).

---

## Experimental Results & Training Dynamics

### Early-Stage Convergence Logs (Epochs 1–7)
Across the 386-image validation set (**921 labeled instances**), training logs demonstrate steady optimization across all four loss terms (`box_loss`, `seg_loss`, `cls_loss`, `dfl_loss`) and rapid gains in box and mask mAP:

| Epoch | `box_loss` | `seg_loss` | `cls_loss` | `dfl_loss` | Box P | Box R | Box mAP50 | Box mAP50-95 | Mask P | Mask R | Mask mAP50 | Mask mAP50-95 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 1.885 | 3.033 | 2.562 | 1.948 | 0.381 | 0.145 | 0.160 | 0.0886 | 0.318 | 0.150 | 0.154 | 0.0858 |
| **2** | 1.887 | 2.960 | 2.482 | 1.950 | 0.365 | 0.177 | 0.139 | 0.0730 | 0.315 | 0.123 | 0.0966 | 0.0552 |
| **3** | 1.762 | 2.878 | 2.321 | 1.848 | 0.333 | 0.259 | 0.237 | 0.1190 | 0.302 | 0.237 | 0.220 | 0.1040 |
| **4** | 1.705 | 2.774 | 2.211 | 1.797 | 0.363 | 0.444 | 0.331 | 0.1810 | 0.337 | 0.359 | 0.262 | 0.1310 |
| **5** | 1.611 | 2.660 | 2.036 | 1.730 | 0.427 | 0.447 | 0.374 | 0.1940 | 0.396 | 0.381 | 0.300 | 0.1410 |
| **6** | 1.533 | 2.550 | 1.900 | 1.669 | 0.558 | 0.487 | 0.487 | 0.2660 | 0.517 | 0.444 | 0.428 | 0.2030 |
| **7** | 1.508 | 2.492 | 1.844 | 1.651 | **0.639** | **0.509** | **0.518** | **0.2940** | **0.598** | **0.470** | **0.464** | **0.2120** |

**Key Observations:**
- Within the first 7 epochs (~3 min 21 sec per epoch at ~2.5 it/s), **Box mAP50 climbed over 3.2×** (`0.160 → 0.518`) and **Mask mAP50 tripled** (`0.154 → 0.464`).
- Simultaneous reductions in `seg_loss` (`3.033 → 2.492`) and `cls_loss` (`2.562 → 1.844`) confirm stable convergence without overfitting.
- *(Note: The saved notebook snapshot captures logs through Epoch 8 at 94% completion (`486/513` batches), while the completed training run produced the exported `best.pt` checkpoint used for evaluation and Gradio deployment.)*

### Custom Mask Visualization & Quantitative Area Computation
In addition to Ultralytics' native rendering (`result.plot()`), the project implements:
1. **Alpha-Blended Test Evaluation (`draw_segmentation`):** Samples 16 random images from `Road_Patches_Cracks_Segmentation_Datasets/test/images` into a 4×4 Matplotlib grid with `alpha = 0.5` mask blending.
2. **Overlap-Free Damage Area Quantification:** To avoid double-counting overlapping instance masks in pothole clusters, RoadSense computes a logical union across all masks above the `0.5` probability threshold:

```python
masks = result.masks.data.cpu().numpy()
total_mask = np.any(masks > 0.5, axis=0)
area = total_mask.mean() * 100
```

---

## Application Interface & Live Demonstration

### Evolution of the User Interface
1. **Prototype Validation UI:** Titled *"Road Potholes & Cracks Segmentation (YOLO11l-seg)"*, deployed over a public `gradio.live` tunnel with upload/webcam input, `Confidence Threshold` (`0.05–0.95`, default `0.25`), `IoU Threshold` (`0.1–0.9`, default `0.7`), `Submit`/`Clear` controls, `Segmentation output`, and a text `Summary` box.
2. **Production RoadSense AI Dashboard (`RoadSense_Model.ipynb`):** Upgraded to a custom CSS dark-theme `gr.Blocks` layout (`#080d16` slate background, `#38bdf8` sky-blue accents, `gr.themes.Soft`) titled **RoadSense AI — Intelligent Road Damage Detection & Segmentation**. Adds clipboard pasting alongside upload/webcam sources, interactive slider tooltips, an **Analyze Road Image** button, and a Markdown **Detection Report** summarizing total defects, class-wise counts, pixel damage coverage percentage, and mean confidence.

### Live Demonstration Test Cases
During live end-to-end evaluation on real-world road imagery retrieved via web image search, the deployed model produced sub-second predictions while ignoring clean asphalt, road shoulders, and horizon elements:

| Test Case | Input Image Description | Model Prediction Output | Diagnostic Summary Reported |
| :--- | :--- | :--- | :--- |
| **Test Case 1** (`00:14 – 00:22`) | Close-up highway asphalt photograph (`OIP.webp`) featuring a large, jagged central pothole with crumbled edges. | Cyan segmentation mask tightly contoured to the eroded cavity; primary label displays `pothole 0.58`. | - **Total detections:** `2`<br>- **Class breakdown:** `pothole: 2`<br>- **Masked area (approx):** `18.66% of image`<br>- **Avg confidence:** `0.44` |
| **Test Case 2** (`00:40 – 00:48`) | Perspective road shot showing a deep pothole surrounded by radial surface fracturing and wet/dark asphalt textures. | Multi-region segmentation overlay isolating distinct cavity zones; visible labels show `pothole 0.78` and `pothole 0.64`. | - **Total detections:** `3`<br>- **Class breakdown:** `pothole: 3`<br>- **Masked area (approx):** `10.58% of image`<br>- **Avg confidence:** `0.64` |

*(Additional prototype validation output in the project report also demonstrates `OIP.webp` segmentation with `2` pothole detections, `19.66%` masked area, and `0.51` average confidence.)*

---

## Engineering Audit & Known Limitations

1. **Duplicate `ClearButton` Instantiation:** In the `gr.Blocks` UI cell, `clear_btn` is initialized once inside the left column (using a placeholder `output_image if False else image_input`) and then overwritten at the bottom of the block with the complete component list. Refactoring to bind `clear_btn` once after all components are declared eliminates redundant widget rendering.
2. **Test Grid Visualization Logic (`draw_segmentation`):** In the standalone Matplotlib 4×4 test cell, `results.masks.data` returns continuous float tensors rather than integer class IDs (`mask == class_id`), and `cv2.cvtColor(image, cv2.COLOR_BGR2RGB)` is invoked twice. Thresholding masks at `> 0.5` and indexing `results.boxes.cls[i]` aligns it with the production `predict()` logic.
3. **2D Image Area vs. Metric Physical Area:** The computed damage percentage (`total_mask.mean() * 100`) reflects *pixel coverage in the 2D image frame* rather than physical $\text{cm}^2$ or $\text{m}^2$, meaning camera distance and tilt affect the reported percentage.
4. **Credential Hygiene:** Roboflow API keys should be stored in environment variables or Colab Secrets (`google.colab.userdata`) rather than hardcoded in notebook cells prior to public commits.

---

## Future Scope

- **Real-Time Video & Dashcam Stream Processing:** Extend inference to MP4 video feeds and RTSP streams using `vid_stride` frame-skipping and object tracking to prevent duplicate defect counting across consecutive frames.
- **Monocular Depth & Severity Grading:** Integrate depth estimation (or stereo/LiDAR calibration) to classify defects into maintenance tiers (*Low / Moderate / Critical*) based on pothole depth and physical surface area.
- **GPS Geotagging & Municipal GIS Dashboard:** Parse EXIF or live mobile GPS coordinates to plot detected defects onto an interactive city map for automated work-order dispatch.
- **Edge Quantization:** Export `best.pt` to **ONNX**, **TensorRT**, or **TFLite (FP16/INT8)** for low-latency deployment on NVIDIA Jetson edge devices and mobile inspection apps.

---

## Project Team & Contributions

| Student Name | GitHub Profile | Primary Responsibilities |
| :--- | :--- | :--- |
| **Abhishek Kaprawan** | [@AbhishekKaprawan2005](https://github.com/AbhishekKaprawan2005) | Dataset sourcing & Roboflow pipeline setup, data augmentation tuning, and quantitative evaluation analysis. |
| **Adarsh Tiwari** | [@Adarsh-hello](https://github.com/Adarsh-hello) | YOLO11l-seg model configuration, Google Colab GPU training & checkpoint management, and validation testing. |
| **Akshar Kumar Talla** | [@aksharkt](https://github.com/aksharkt) | Gradio UI/UX architecture (`RoadSense AI` CSS & Blocks design), inference logic, area-coverage computation, and repository maintenance. |

---

## Technology Stack & References

1. **Ultralytics YOLO11:** Jocher, G., et al. — Ultralytics YOLO11 Instance Segmentation Framework (`yolo11l-seg.pt`, `v8.4.233`).
2. **PyTorch:** Deep learning tensor computation and Automatic Mixed Precision (`torch 2.14.1+cu130`).
3. **Roboflow:** Dataset management and YOLOv8 polygon export (`road-potholes-and-cracks-jmxtp`, Version 6).
4. **Gradio:** Interactive web-based machine learning interface and public tunnel deployment.
5. **OpenCV & NumPy:** Image color-space conversion (`RGB ↔ BGR`), mask resizing, and vectorized coverage calculation.
