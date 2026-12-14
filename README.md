# SmartWaste AI – Waste Detection System

## 1. Project Overview
SmartWaste AI is an AI-based waste detection system developed using YOLOv8. It identifies and classifies waste objects from uploaded images.

## 2. Objectives
- Detect waste objects using deep learning.
- Classify waste into different categories.
- Display detected objects with bounding boxes.
- Show confidence scores for predictions.

## 3. Technologies Used
- Python
- YOLOv8
- Ultralytics
- PyTorch
- Gradio
- Google Colab

## 4. Dataset
The project uses the TrashNet dataset from Roboflow Universe.

Dataset: https://universe.roboflow.com/polygence-project/trashnet-a-set-of-annotated-images-of-trash-that-can-be-used-for-object-detection/dataset/19

License: CC BY 4.0

### Dataset Distribution

The dataset was divided into training, validation and testing subsets.

- Training images: 1,757
- Testing images: 264
- Training annotations: 1,757
- Number of classes: 6

The dataset contains annotated waste images for object detection.

### Waste Categories
1. Cardboard
2. Glass
3. Metal
4. Paper
5. Plastic
6. Trash

## 5. Model Training
- Model: YOLOv8 Nano
- Epochs: 20
- Image Size: 640 x 640
- Batch Size: 16
- Training Platform: Google Colab
- GPU: NVIDIA Tesla T4

The model was initialized using pretrained YOLOv8 Nano weights and fine-tuned on the custom waste detection dataset.

## 6. Model Evaluation

Evaluation results on the test dataset:

| Metric | Result |
|---|---:|
| Precision | 85.37% |
| Recall | 86.10% |
| mAP@50 | 93.00% |
| mAP@50-95 | 78.80% |

### Manual Testing Observation

The application was also tested using six separate unseen images representing the six waste categories. Two images were correctly classified, while four were misclassified.

This observation indicates that the model's performance on unfamiliar real-world images can differ from its evaluation performance on the prepared test dataset. Further dataset improvements are required to improve generalization.

## 7. Application Features
- Upload an image.
- Detect waste objects.
- Display bounding boxes.
- Show predicted waste categories.
- Display confidence percentages.

## 8. How to Run

Install dependencies:

pip install -r requirements.txt

Run the application:

python app.py

## 9. Limitations
The model may misclassify unfamiliar images and may not detect every object in crowded waste scenes. Its performance depends on the training dataset and image conditions.

## 10. Future Scope
- Improve the dataset with more diverse images.
- Add multiple-object detection examples.
- Improve classification performance.
- Extend the system for real-world waste management.

## 11. Project Purpose
Developed as an academic Advanced Machine Learning project.
