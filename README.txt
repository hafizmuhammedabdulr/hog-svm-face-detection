ENSE 812 - Assignment A05
Face Detection with a Sliding Window

Student: Hafiz Muhammad Abdul Rehman

## 1. Overview

This assignment implements a face detector using Histogram of Oriented Gradients (HoG), a linear Support Vector Machine (SVM), multiscale sliding-window detection, and non-maximum suppression.

The main implementation is in code/student_code.py. Experimental results and visualizations are documented in html/index.html.

## 2. Implementation

The following functions were implemented:

- get_positive_features(): Extracts HoG features from positive face images.
- get_random_negative_features(): Samples non-face patches and extracts their HoG features.
- train_classifier(): Trains a linear SVM using positive and negative training features.
- mine_hard_negs(): Mines incorrectly classified non-face patches for retraining.
- run_detector(): Performs multiscale sliding-window face detection and non-maximum suppression.

## 3. Training Data

Original positive examples: 6,713

Random negative examples: 10,000

HoG feature dimensions: 1,116

Hard negatives mined: 1,246

## 4. Experimental Results

| Experiment | Average Precision |
|---|---|
| Initial single-scale detection | 0.263 |
| Initial multiscale detection, scale factor 0.65 | 0.671 |
| Multiscale detection, scale factor 0.85 | 0.726 |
| Multiscale with real random negatives | 0.852 |
| Multiscale with hard-negative mining | 0.834 |
| Extra credit: horizontal face flipping | 0.862 |

## 5. SVM Regularization Experiment

The regularization parameter C was tested using two values.

C = 0.0001: AP = 0.683

C = 0.05: AP = 0.852

The experiments showed that C = 0.05 provided better detection performance under the tested configuration.

## 6. Extra Credit - Horizontal Face Flipping

Horizontal face-flipping data augmentation was implemented to increase the number of positive training examples.

Each original positive face image was horizontally flipped, and a new HoG descriptor was extracted.

Original positive examples: 6,713

Additional flipped examples: 6,713

Total augmented positive examples: 13,426

Negative examples: 10,000

Total augmented training examples: 23,426

A separate linear SVM was trained using the augmented positive examples and the original negative examples, with C = 0.05.

The augmented classifier achieved an Average Precision of 0.862, compared with 0.852 for the baseline classifier.

This represents an absolute improvement of 0.010 AP, or one percentage point.

The augmentation experiment was performed in code/proj5.ipynb. The augmented model was saved separately as svm_augmented.joblib in the results directory during experimentation.

## 7. Hard-Negative Mining

The initial classifier was used to identify false-positive detections in negative training images.

A total of 1,246 hard-negative examples were extracted and combined with the original 10,000 random negative examples.

The retrained classifier achieved AP = 0.834, compared with AP = 0.852 for the random-negative baseline.

## 8. Report and Evaluation

The HTML report is located at:

html/index.html

It describes the implementation, experiments, performance comparisons, and extra-credit augmentation.

## 9. Notes for Grading

The primary implementation is in code/student_code.py.

The horizontal face-flipping augmentation experiment is documented in this README and in the HTML report. Its notebook implementation uses horizontally flipped positive images to generate additional HoG training features.

The highest measured Average Precision was 0.862.