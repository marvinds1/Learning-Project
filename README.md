# Learning Project

A collection of coursework notebooks from my Computer Science studies, covering deep learning, classical machine learning, pattern recognition and digital image processing. Most notebooks were written for Google Colab and are kept as a record of the exercises; they are not a packaged library.

Contents are in three folders:

| Folder | Focus |
|---|---|
| `DeepLearning/` | ANN, CNN, and transfer learning / ResNet / VGG16 for image classification |
| `MachineLearning(General)/` | Classical ML, ensembles, fuzzy logic, text and audio feature extraction |
| `PengolahanCitraDigital/` | Digital image processing implemented mostly from scratch with NumPy / OpenCV |

Notebook text is mostly in Indonesian. Datasets are not included in the repository (see [Notes](#notes)).

## DeepLearning

| Notebook | Topic | Dataset | Method / model | Result visible in outputs |
|---|---|---|---|---|
| `ANN/Implementasi ANN (fully conmected layer).ipynb` | Handwritten digit recognition | MNIST (`keras.datasets`) | Fully connected network (Flatten + Dense), then a small CNN (Conv2D + MaxPooling), Keras Sequential, 10 epochs | Dense: test accuracy 0.9732; CNN: test accuracy 0.9885 |
| `ANN/Implementasi ANN menggunakan keras.ipynb` | Iris classification | Iris (`sklearn.datasets`), split 108/27/15 | Keras Sequential, Dense(64, relu) + softmax, Adam, 64 epochs, 515 parameters | Test accuracy 1.0 (15 test samples) |
| `ANN/Implementasi ANN menggunakan library scikit-learn.ipynb` | Iris classification | Iris, split 108/27/15 | `MLPClassifier` (100 hidden units, logistic activation) | Validation accuracy 0.963, test accuracy 0.933 |
| `CNN_Project_for_identify_Dataset_Fashion_MNIST.ipynb` | Clothing image classification | Fashion-MNIST (60k train / 10k test) | CNN with 2 conv + 2 max-pool layers; experiments with BatchNormalization, Dropout, and learning-rate search with `keras_tuner` RandomSearch (5 trials) | Baseline val. accuracy about 0.904 at epoch 10; with BatchNorm about 0.905 (train 0.989, i.e. overfitting); Dropout about 0.890; best random-search val. accuracy 0.912 |
| `Final_Project_DL_resnet34.ipynb` | Facial expression recognition (5 classes: angry, fearful, happy, sad, surprised) | Image folders `train/` (24,278 images) and `test/` (5,998 images), 48x48 | ResNet34 implemented by hand with the Keras functional API (blocks 3-4-6-3), Dense 2048/1024 head, Adam 1e-3, EarlyStopping | Stopped at epoch 15 with validation accuracy about 0.60 |
| `Final_Project_DL_resnet50.ipynb` | Same task | Same | `ResNet50V2` (ImageNet weights, `include_top=False`) with Dense 2048/1024 head | Stopped at epoch 11 with validation accuracy about 0.43 (unstable validation loss) |
| `Final_Project_DL_vgg16.ipynb` | Same task | Same | `VGG16` (ImageNet weights) with Dense 2048/1024 head | Stopped at epoch 11 with validation accuracy about 0.59 (very large validation loss) |

## MachineLearning(General)

| Notebook | Topic | Dataset | Method / model | Result visible in outputs |
|---|---|---|---|---|
| `Machine Learning in Agriculture Starter.ipynb` | Crop damage prediction (alive / damaged by other causes / damaged by pesticides) | Tabular crop and pesticide data (`train`/`test` CSV, ~28.9k test rows) | EDA with cufflinks, SMOTE oversampling, LightGBM, CatBoost, XGBoost, 5-fold CV, ensembled predictions | Weighted F1 averaged over 5 folds: 0.813 (LightGBM) and 0.802 (CatBoost) |
| `Sistem Fuzzy.ipynb` | Rainfall level prediction | Rule base from an expert system (no dataset) | Mamdani fuzzy inference with `scikit-fuzzy`: temperature, humidity, wind as inputs, rain as output, 13 rules | Output tested on random in-range inputs; membership plots |
| `Tugas 1 Machine Learning.ipynb` | Exploratory data analysis | `TopDistributors.csv` | `describe`, correlation, histograms, regression plots (seaborn) | EDA plots only |
| `Tugas 1 Pengenalan Pola_...ipynb` | Text feature extraction | Two short documents | TF-IDF implemented from scratch (term frequency, IDF, no libraries) | Computed TF / TF-IDF tables |
| `Tugas 2 Pengenalan Pola_...ipynb` | Audio feature extraction | `BabyElephantWalk60.wav` | Windowing with `sliding_window_view`; energy, zero-crossing rate and energy-entropy histograms implemented without libraries (`librosa` only for loading/plotting) | Feature histograms |
| `Tugas 2_MachineLearning_No.1_...ipynb` | Classifier comparison | Haberman survival (`haberman.data`), 80/20 split, standard scaling | KNN, Gaussian Naive Bayes, SVM | Test accuracy: KNN 0.629, Naive Bayes 0.613, SVM 0.597 |
| `Tugas 2_MachineLearning_No.2_...ipynb` | Hyperparameter tuning | Haberman survival | `GridSearchCV` (5-fold, ROC AUC) for KNN (k in 1-30), SVC, Bernoulli NB | Best CV ROC AUC: KNN 0.746 (k=30), SVC 0.728 (C=1000, gamma=1), BernoulliNB 0.644 (alpha=0.01); final test accuracy 0.597 |

## PengolahanCitraDigital (digital image processing)

| Notebook | Topic | Method | Result |
|---|---|---|---|
| `PCD_Assignment01.ipynb` | Image histogram and non-uniform quantization | Mean-based and median-based quantization with configurable K, implemented from scratch | Quantized images with histograms |
| `PCD_Assignment02/PCD_Assignment02.ipynb` | Image enhancement | Contrast stretching (low-contrast image), brightening (dark image), darkening (bright image); sample images included in the folder | Before / after images |
| `PCD_Assignment03.ipynb` | Segmentation and morphology | RGB and grayscale histograms, negative thresholding segmentation, morphological convolution, dilation, erosion, opening and closing implemented without libraries; segmentation compared with and without morphology | Before / after segmentation masks |

## Skills demonstrated

- Neural networks in Keras and scikit-learn: dense nets, CNNs, regularization (BatchNorm, Dropout), early stopping, hyperparameter search
- Transfer learning (ResNet50V2, VGG16) and a from-scratch ResNet34 using the functional API
- Classical ML: KNN, Naive Bayes, SVM, gradient boosting (LightGBM, CatBoost, XGBoost), cross-validation, GridSearchCV, SMOTE for class imbalance
- Fuzzy logic (Mamdani inference)
- Signal and text feature engineering implemented from scratch (TF-IDF, audio energy / ZCR / entropy)
- Classic image processing algorithms written without high-level library calls
- Exploratory data analysis and visualization (pandas, seaborn, matplotlib, cufflinks)

## How to run

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

- Notebooks that mount Google Drive (`google.colab`) are intended for Google Colab. Locally, replace the Drive paths with local paths to the datasets.
- `Final_Project_DL_*` notebooks expect `train/` and `test/` image folders (one subfolder per class) next to the notebook and benefit from a GPU.
- Place `TopDistributors.csv`, `haberman.data`, the crop-damage CSVs and `BabyElephantWalk60.wav` where the notebooks expect them.
- The image processing notebooks need the sample images in the same folder (only `PCD_Assignment02` ships them).

## Notes

- Datasets and trained models are not versioned; `.gitignore` excludes common data and model file types.
- `requirements.txt` lists the latest stable releases of the imported packages at the time of writing. The notebooks were written against older versions and have not been re-executed with these pins, so some legacy calls may need small updates (for example `sklearn.metrics.plot_confusion_matrix` was removed from scikit-learn in favour of `ConfusionMatrixDisplay`, and the notebooks log the metric key `acc` from older Keras).
- The facial-expression models perform modestly (validation accuracy 0.43 to 0.60); the notebooks are exercises rather than tuned solutions.
- Outputs are stored inside the notebooks, so metrics quoted above can be checked without re-running.
