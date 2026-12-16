# Face Detection Using HOG and SVM

A classical computer vision project implementing automatic face detection using Histogram of Oriented Gradients (HOG), linear Support Vector Machines (SVM), multiscale sliding-window detection, and non-maximum suppression.

## Project Overview

The objective is to detect human faces at different locations and scales within images using handcrafted visual features and supervised machine learning.

The best-performing detector achieved an Average Precision (AP) of **86.2%** through horizontal face-flipping augmentation.

## Technologies Used

- Python
- NumPy
- Scikit-learn
- Histogram of Oriented Gradients (HOG)
- Support Vector Machines (SVM)
- Jupyter Notebook
- Matplotlib

## Training Data

| Parameter | Value |
|---|---:|
| Original positive face images | 6,713 |
| Random negative examples | 10,000 |
| HOG feature dimensions | 1,116 |
| Mined hard negatives | 1,246 |
| Augmented positive examples | 13,426 |
| Total augmented training examples | 23,426 |

The original datasets are not included in this repository.

## Detection Pipeline

1. Extract HOG descriptors from positive face images.
2. Sample negative patches from non-face images.
3. Train a linear SVM classifier.
4. Generate multiscale image representations.
5. Apply sliding-window classification.
6. Map detected bounding boxes to original image coordinates.
7. Apply non-maximum suppression to remove overlapping detections.
8. Evaluate detection performance using Average Precision.

## Experimental Results

| Experiment | Average Precision |
|---|---:|
| Initial single-scale detection | 26.3% |
| Multiscale detection (scale factor 0.65) | 67.1% |
| Multiscale detection (scale factor 0.85) | 72.6% |
| Multiscale with real random negatives | 85.2% |
| Hard-negative mining | 83.4% |
| Horizontal flipping augmentation | **86.2%** |

## HOG Feature Visualization

The learned SVM weights represent visual gradient patterns associated with human faces.

![HOG Template](html/hog_template_1.png)

![Additional HOG Visualization](html/hog_template_2.png)

## Detection Performance

### Precision-Recall Curve

![Precision Recall](html/multiscale_precision_recall.png)

### Detection Evaluation Curve

![Detection Evaluation](html/multiscale_roc.png)

The exact classifier configuration associated with these saved evaluation plots requires further verification.

## Hyperparameter Optimization

The SVM regularization parameter was evaluated using two configurations.

| Regularization Parameter C | Average Precision |
|---|---:|
| 0.0001 | 68.3% |
| 0.05 | 85.2% |

The selected configuration was C = 0.05 with a multiscale factor of 0.85.

## Data Augmentation

Horizontal flipping was applied to all 6,713 positive face images, doubling the number of positive training examples to 13,426.

This improved Average Precision from 85.2% to 86.2%, an absolute improvement of one percentage point.

## Hard-Negative Mining

A total of 1,246 false-positive patches were collected and used to retrain the classifier.

Although hard-negative mining was successfully implemented, it reduced Average Precision from 85.2% to 83.4% in this experiment.

## Key Skills Demonstrated

- Classical computer vision
- Object detection
- Image feature extraction
- Support Vector Machines
- Multiscale image processing
- Non-maximum suppression
- Hyperparameter optimization
- Data augmentation
- Precision-recall evaluation
- Experimental analysis

## Limitations and Future Work

- Sensitivity to facial orientation and occlusion.
- Computational cost of sliding-window detection.
- Further evaluation on diverse test environments.
- Comparison with modern deep learning-based face detectors.

## Project Background

Developed as part of graduate-level Computer Vision coursework at the University of Regina.

## Author

Hafiz Muhammed Abdul Rehman

Master's Student — Software Systems Engineering
