# SmartText Detection

SmartText Detection is a pair of Streamlit applications for detecting, recognizing, and visualizing text in uploaded images. The project includes an EasyOCR baseline and a PaddleOCR application; each can be run independently.

## Problem statement

Text in images can be difficult to locate and extract manually. The applications accept an image, run an OCR pipeline, draw detected regions, show recognized text and confidence values, and provide downloadable results. PaddleOCR additionally requests word-level boxes and refines them against pixels in the detected region when refinement is reliable.

## Features

- Upload common raster image formats: PNG, JPG/JPEG, WEBP, BMP, TIFF, and GIF.
- Choose a minimum recognition-confidence threshold.
- View detected text, confidence values, and bounding boxes.
- Compare the source image with an annotated image.
- Export recognized results as CSV and download the annotated image.
- Run either OCR implementation as a separate Streamlit app.
- The EasyOCR baseline exposes its text-detection and text-linking controls.
- The PaddleOCR app requests PaddleOCR 3.x word boxes and draws word-level results.

## Technologies

- Python 3.11
- Streamlit
- EasyOCR
- PaddleOCR 3.x with PaddlePaddle
- OpenCV, NumPy, pandas, and Pillow

## Project structure

```text
smarttext-detection/
├── src/
│   ├── app.py                 # EasyOCR baseline
│   └── paddle_app.py          # PaddleOCR application
├── .gitignore
├── README.md
└── requirements.txt
```

The applications are standalone scripts and do not import each other. No `assets/` directory is included because the project currently has no checked-in screenshots or sample images.

## Installation

Use Python 3.11 and create a virtual environment from the project root.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents activation, run the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The dependency pins reflect the versions used by the existing project environments. PaddleOCR 3.8.0 is paired with PaddlePaddle 3.2.2; PaddleX brings in PaddleOCR's additional runtime requirements. The project uses both `opencv-python-headless` (EasyOCR's dependency) and `opencv-contrib-python` (PaddleX's pinned dependency); both distributions provide the `cv2` module.

OCR model files are not part of this repository. The OCR libraries may download model files on first use and keep them in their local caches.

## Run the PaddleOCR application

From the project root with the environment activated:

```powershell
python -m streamlit run src/paddle_app.py
```

## Run the EasyOCR baseline

From the project root with the same environment activated:

```powershell
python -m streamlit run src/app.py
```

Streamlit prints a local URL when the application starts. Open that URL in a browser.

## Usage

1. Choose the application you want to run.
2. Upload an image using one of the supported formats.
3. Adjust the available detection and confidence controls in the sidebar.
4. Select **Detect Text**.
5. Review the recognized text, confidence values, and annotated image.
6. Use the CSV and annotated-image download buttons to save results.

The PaddleOCR and EasyOCR applications use separate OCR engines and may return different text, confidence values, and boxes for the same image.

## Limitations

- OCR quality depends on image resolution, contrast, orientation, font, and background complexity.
- Background patterns and text on unrelated objects can be recognized as text; confidence and geometry checks cannot reliably identify the semantic region of interest.
- PaddleOCR's confidence in the current word-level output is associated with its recognized text line, so words on one line share that score.
- PaddleOCR model initialization and first-use model downloads can take time.
- The apps are configured for the current PaddlePaddle and EasyOCR pipelines; GPU acceleration is not enabled by these scripts.

## Possible future improvements

- Add a curated sample-image set and automated tests for both OCR output formats.
- Allow users to define a region of interest to suppress detections outside the target area.
- Add optional application-specific dependency files if the two OCR stacks need to be isolated further.
