# Cataract Detection from Eye Images Using Digital Image Processing

Mini project for a Digital Image Processing course. The application loads an eye
photograph, runs the classic DIP chain (acquisition → resizing → grayscale →
noise removal → enhancement → segmentation → feature extraction) and classifies
the image as **NORMAL EYE** or **CATARACT DETECTED** with a trained machine
learning model and a confidence score.

> **Academic honesty / safety notice**
> This is an **educational prototype**. It is not a medical device, it does not
> diagnose anything and it must never be used for real clinical decisions.
> The accuracy printed by the training script depends completely on the dataset
> you use - no numbers are hard-coded or faked anywhere in this project.

---

## 1. Project structure

```
c2 tra/
├── config.py            all paths and parameters (image size, kernels, classes, ...)
├── preprocessing.py     DIP steps 1-6  (acquisition, resize, gray, denoise, CLAHE, segmentation)
├── features.py          DIP step 7     (intensity, GLCM texture, colour features)
├── model.py             DIP step 8     (dataset loading, training, evaluation, prediction)
├── train_model.py       command line training script (writes the model + report)
├── gui.py               Tkinter graphical interface
├── main.py              entry point -> opens the GUI
├── requirements.txt     Python dependencies
├── dataset/
│   ├── normal/          labelled normal eye images      (label 0)
│   └── cataract/        labelled cataract eye images    (label 1)
└── models/              trained model + training report (created by training)
```

Code map for the demonstration:

| Pipeline step | Function |
|---|---|
| 1. Image acquisition | `preprocessing.load_image()` |
| 2. Image resizing | `preprocessing.resize_image()` |
| 3. Grayscale conversion | `preprocessing.to_grayscale()` |
| 4. Noise removal | `preprocessing.remove_noise()` |
| 5. Image enhancement | `preprocessing.clahe_equalisation()` / `enhance_image()` |
| 6. Image segmentation | `preprocessing.segment_eye()` |
| 7. Feature extraction | `features.extract_feature_dict()` |
| 8. Classification | `model.train()` / `model.predict()` |

---

## 2. Install the dependencies (Windows PowerShell)

Open PowerShell in the project folder and run:

```powershell
cd "c:\Users\dell\Downloads\c2 tra"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1` ("running scripts is disabled"), run
this once in the same window and try again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Quick check that everything is importable:

```powershell
python -c "import cv2, numpy, matplotlib, PIL, sklearn, tkinter; print('dependencies OK')"
python -m tkinter
```

`python -m tkinter` must open a small "tk" window - that confirms the GUI
toolkit is available. Close it again.

If you do not want a virtual environment, you can install the packages
globally instead:

```powershell
python -m pip install -r requirements.txt
```

---

## 3. Prepare the dataset

The project expects **two labelled folders**:

```
dataset/normal/      -> normal eye photographs
dataset/cataract/    -> cataract eye photographs
```

Rules:

* Supported formats: `.jpg .jpeg .png .bmp .tif .tiff .webp`
* The two classes must be **eye photographs of the same kind** (all slit-lamp
  photos or all fundus photos). Mixing both types makes the classifier learn
  the camera instead of the cataract.
* Use a **balanced** dataset (roughly the same number of images per class) and
  at least 20 images per class - `MIN_IMAGES_PER_CLASS` in `config.py` refuses
  to train with less. 100-300 images per class give a far more meaningful model.

Public, properly labelled datasets you can use (Kaggle account required):

| Dataset | Content | Link |
|---|---|---|
| Cataract Image Dataset | normal / cataract eye photos | https://www.kaggle.com/datasets/nandanp6/cataract-image-dataset |
| Cataract dataset | normal / cataract eye photos | https://www.kaggle.com/datasets/jr2ngb/cataractdataset |
| Cataract Photo Image Dataset | normal / cataract colour photos | https://www.kaggle.com/datasets/rifdana/cataract-photo-image-dataset |
| Eye Diseases Classification | normal, cataract, glaucoma, diabetic retinopathy | https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification |
| Ocular Disease Recognition (ODIR-5K) | fundus images with doctor keywords (cataract among them) | https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k |

Workflow: download the archive → unzip it → copy the normal images into
`dataset\normal` and the cataract images into `dataset\cataract`.

With the Kaggle CLI that looks like this:

```powershell
python -m pip install kaggle
python -m kaggle datasets download -d nandanp6/cataract-image-dataset -p downloads --unzip
```

Afterwards just copy the images into the two folders (the training script shows
the exact folder path of each class).

If a class folder is empty, `python train_model.py` stops with a clear message
instead of training an unusable model.

---

## 4. Train the model

```powershell
python train_model.py
```

What happens:

1. every dataset image goes through the whole DIP pipeline,
2. 20 features per image are extracted (brightness, contrast, entropy,
   Laplacian variance, edge density, ROI statistics, 5 GLCM texture features,
   mean/std of the B, G and R channels),
3. a `StandardScaler` + `RandomForestClassifier` pipeline is trained on a
   stratified train/test split,
4. the model is validated with stratified cross validation,
5. the model is saved and a report is written.

Output files:

* `models/cataract_model.joblib` - trained model, feature names and metadata
* `models/training_report.txt` - accuracy, classification report, confusion matrix, feature importances
* `models/training_report.png` - confusion matrix + feature importance chart

Useful options:

```powershell
python train_model.py --test-size 0.3      # 30 % of the images for testing
python train_model.py --cv 10              # 10-fold cross validation
python train_model.py --dataset my_data    # use another dataset root folder
python train_model.py --model-out models\v2.joblib
```

Re-run the training whenever you add, remove or re-label images.

---

## 5. Run the application

```powershell
python main.py
```

The window offers:

| Button | Action |
|---|---|
| **Upload Image** | choose an eye image from the computer (invalid files show a clear error) |
| **Enhance Image** | shows the noise removal + CLAHE enhanced image in the right panel |
| **Detect Cataract** | runs the complete pipeline and the trained model |
| **Clear Image** | resets the images, the result and the feature table |
| **Exit** | closes the application |

The interface displays the original image, the processed image, the predicted
class (**NORMAL EYE** / **CATARACT DETECTED**), the confidence score, the class
probabilities, the segmentation method that was used and the extracted feature
values. The status bar at the bottom shows what the program is doing.

---

## 6. Working inside VS Code

1. `File → Open Folder...` → select `c:\Users\dell\Downloads\c2 tra`.
2. Open a terminal: `Terminal → New Terminal` (or `` Ctrl+` ``).
3. Select the interpreter: `Ctrl+Shift+P` → `Python: Select Interpreter` →
   choose `./.venv/Scripts/python.exe`. If the venv does not appear, run
   `.\.venv\Scripts\Activate.ps1` in the terminal first.
4. Install the dependencies (section 2), prepare the dataset (section 3).
5. Train once: `python train_model.py`.
6. Press `F5` (or `python main.py`) to start the application.

Optional `settings.json` for a nice demo:

```json
{
  "python.defaultInterpreterPath": ".venv\\Scripts\\python.exe",
  "editor.rulers": [100]
}
```

---

## 7. What the program does internally

1. **Acquisition** - the image is read with `cv2.imdecode`, so also non-English
   file names work on Windows.
2. **Resizing** - letterbox resize to 256 x 256 so the eye is not distorted.
3. **Grayscale** - `cv2.cvtColor(..., COLOR_BGR2GRAY)`.
4. **Noise removal** - Gaussian blur (random noise) + median filter
   (salt-and-pepper noise).
5. **Enhancement** - CLAHE (`clipLimit = 2.0`, tile grid 8 x 8); global
   histogram equalisation is also implemented and can be selected with
   `enhance_image(gray, method="hist")`.
6. **Segmentation** - three strategies: Hough circle transform (iris/pupil),
   Otsu threshold + largest dark region, centre-crop fallback. The result is a
   circular region of interest (ROI) around the lens/pupil.
7. **Feature extraction** - 20 features:
   * global brightness mean, standard deviation (contrast), Shannon entropy,
     variance of the Laplacian (sharpness), Canny edge density,
   * the same statistics inside the segmented ROI plus the ROI/global
     brightness ratio,
   * GLCM (16 gray levels, 4 directions) contrast, dissimilarity, homogeneity,
     energy, correlation,
   * mean and standard deviation of the blue, green and red channel.
8. **Classification** - the feature vector goes into the trained
   `StandardScaler + RandomForest` pipeline; `predict_proba` provides the
   confidence score.

**Why these features?** A cataract makes the lens look cloudy/milky. That
increases the brightness inside the segmented region while reducing the local
contrast and the texture detail - exactly what the ROI and GLCM features
measure. The training report shows which features the Random Forest actually
relied on (importances).

---

## 8. Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError: No module named 'cv2'` | the virtual environment is not active / the wrong interpreter is selected: `.\.venv\Scripts\Activate.ps1` and `Python: Select Interpreter` |
| `Trained model not found ...` in the GUI | run `python train_model.py` after filling both dataset folders |
| `At least 20 images per class are required ...` | add more labelled images, or lower `MIN_IMAGES_PER_CLASS` in `config.py` |
| `running scripts is disabled on this system` | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| `python -m tkinter` fails | reinstall Python from python.org and keep the *tcl/tk and IDLE* option enabled |
| Accuracy looks too good / too bad | verify both folders contain images of the same kind, are balanced and correctly labelled; read `models/training_report.png` |
| Wrong class on one image | check the segmentation step in the processed panel - a wrong ROI also gives wrong features |

---

## 9. Reporting the results

For your report/demonstration use the numbers produced on **your own run**:

* `models/training_report.txt` - test accuracy, cross validation accuracy,
  classification report, confusion matrix, feature importances
* `models/training_report.png` - the same numbers as charts

Typical behaviour with a few hundred balanced, correctly labelled images is
around 80-95 % test accuracy; the exact value must come from your training run,
never from a number written in advance.
