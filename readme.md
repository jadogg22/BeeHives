# 🐝 High-Resolution YOLOv8x Hive Cell Detection

**CS5600/6600: Intelligent Systems — Final Project** **Author:** Jaden Anderson

**Date:** Fall 2025

## 📋 Project Overview

This project scales hive cell detection to a professional level by moving from a standard YOLOv8s (Project 1) to a high-capacity **YOLOv8x** model trained at a native **1920 × 1088 resolution**.

The goal was to overcome the "low-resolution barrier" that prevented smaller models from distinguishing between visually similar textures, such as **Capped Honey vs. Pollen** or **Wet Larvae vs. Empty Cells**.

### Key Achievements:

* **Maximized Recall:** Improved Recall from **0.33 → 0.46**, ensuring more hive cells are caught by the model.
* **Infrastructure Migration:** Transitioned from a local 3080 Ti to an **NVIDIA RTX 6000 (Blackwell)** on RunPod to handle the ~80GB VRAM requirements.
* **High-Res Inference:** Proven detection capabilities on 1080p source imagery without downscaling loss.

---

## 🛠 Infrastructure & Challenges

Training a 68M-parameter model at full 1080p is a "heavy lift." This project documented several real-world engineering hurdles:

* **VRAM Wall:** Scaling resolution 3x increased memory demand by ~9x, requiring a 96GB VRAM GPU.
* **Storage Disaster:** Encountered a mid-training crash at Epoch 100 due to local disk saturation (50GB limit), leading to a significant performance "plunge."
* **Spot Instance Issues:** Navigated the instability of spot instances and data transfer bottlenecks using `gdown` for cloud synchronization.

---

## 📊 Results & Metrics

Despite the "Epoch 100 Disaster" and the challenges of **Sparse Ground Truth**, the model outperformed the baseline in the metric that mattered most for this domain: **Recall**.

| Metric | Project 1 (YOLOv8s) | Peak (Epoch 100) | Final (Epoch 200) |
| --- | --- | --- | --- |
| **Recall** | 0.332 | **0.460** | 0.446 |
| **mAP@50** | 0.244 | **0.281** | 0.257 |
| **Precision** | 0.887 | **0.263** | 0.241 |

> **Note on Precision:** Low precision scores are attributed to the model identifying valid but **unlabeled** instances in a high-entropy dataset. As suggested by the dataset curator, manual verification of these "False Positives" often reveals them to be True Positives missed during human annotation.

---

## 🚀 Quick Start: Inference

To run a prediction on a new hive frame image, use the following CLI command. We recommend a low confidence threshold to leverage the model's high-recall training.

```bash
# Clone Ultralytics
pip install ultralytics

# Run detection on a sample image
yolo detect predict \
  model=weights/best.pt \
  source=path/to/your/image.jpg \
  conf=0.10

```

---

## 📂 Project Structure

* `/blackwell_output/train6/`: Contains training curves, confusion matrices, and weights.
* `/data/`: Dataset configuration files (`hf_dataset.yaml`).
* `report.md`: The detailed deep-dive into the methodology and recovery steps.
* `yolo_fail.png`: Visual analysis of edge-case failures.

---

## 🤝 Acknowledgments

Special thanks to the course instructor for providing the annotated Hive Frame dataset and for the insights regarding **Method 5 (Acceptance of Label Noise)** in high-entropy computer vision tasks.

---

## 📄 License

This project is for educational purposes as part of the CS5600/6600 curriculum.

---