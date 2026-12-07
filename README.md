# Image_processing: face image gender classifier with PCA + SVM

**A Jupyter notebook that classifies face photos as female or male using classic machine learning: grayscale images are flattened, reduced with PCA and classified with an RBF-kernel SVM in scikit-learn.**

It was my final project for the ALX programme: a small, end-to-end image classification pipeline without deep learning.

## What it does

1. **Load**: reads every image in `ML DATASET/`, converts it to grayscale with OpenCV and resizes it to 150 × 150. The label comes from the file name (`female 12.jpg` → `female`).
2. **Prepare**: flattens each image into a 22,500-value vector and shows a grid of samples.
3. **Train**: 80/20 train/test split, then a pipeline of `PCA(n_components=150, svd_solver="randomized", whiten=True)` and `SVC(kernel="rbf", class_weight="balanced")`.
4. **Evaluate**: classification report and a confusion-matrix heatmap.
5. **Predict**: a `predict()` helper that labels a single image vector.

The outputs saved in the notebook come from an earlier run on a larger set of images (116 test images, 0.84 accuracy). Re-run it on the bundled dataset for numbers that match this repo.

## Dataset

`ML DATASET/` holds 200 JPEG face images: 100 named `female N.jpg` and 100 named `male N.jpg`.

## Tech stack

Python 3, Jupyter, OpenCV (`cv2`), NumPy, pandas, scikit-learn, Matplotlib, seaborn.

## Run it

```bash
pip install notebook opencv-python numpy pandas scikit-learn matplotlib seaborn
jupyter notebook "machine learning project.ipynb"
```

The second cell reads the dataset from a Windows path. Change both paths in that cell to your local `ML DATASET` folder (for example `"ML DATASET"`), and make the `reshape(200, ...)` in the following cell match the number of images you load.

## Project layout

```
machine learning project.ipynb   the full pipeline: load, train, evaluate, predict
ML DATASET/                      200 labelled face images
```

## Author

Bereket Zelalem.
