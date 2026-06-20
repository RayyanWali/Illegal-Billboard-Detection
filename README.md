# Illegal Billboard Detection (YOLOv8)

A custom-trained YOLOv8 model that detects illegal/unauthorized billboards in images, videos, or a live webcam feed. This project was originally prototyped in Google Colab and has been restructured here to run locally in VS Code.

## Project Structure

```
billboard-detection/
├── models/
│   └── best.pt          # Your custom-trained YOLOv8 weights
├── src/
│   └── detect.py         # Main detection script
├── sample_images/        # Put test images here
├── outputs/               # Auto-created — annotated results land here (not committed to git)
├── requirements.txt
├── .gitignore
└── README.md
```

## 1. Prerequisites

- Python 3.9–3.11 installed ([python.org](https://www.python.org/downloads/))
- VS Code with the Python extension installed
- (Optional but recommended) A GPU with CUDA for faster inference — CPU works fine too, just slower

## 2. Setup

Open this folder in VS Code, open a terminal (`` Ctrl+` ``), then run:

**Windows (PowerShell):**
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

In VS Code, select this `venv` as your Python interpreter: `Ctrl+Shift+P` → "Python: Select Interpreter" → choose the one inside `venv/`.

> The first `pip install` will also pull in PyTorch automatically as a dependency of `ultralytics`. This can take a few minutes.

## 3. Run Detection

Place a test image in `sample_images/`, then run:

```bash
python src/detect.py --source sample_images/your_image.jpg --show
```

Other usage:

```bash
# Run on an entire folder of images
python src/detect.py --source sample_images/

# Run on a video file
python src/detect.py --source path/to/video.mp4

# Run live on your webcam (press 'q' in the preview window to quit)
python src/detect.py --source 0 --show

# Adjust confidence threshold (default 0.25)
python src/detect.py --source sample_images/your_image.jpg --conf 0.4
```

Annotated results are saved automatically to `outputs/predict/`. Use `--no-save` to skip saving, or `--show` to pop up a live preview window.

## 4. Pushing This Project to GitHub

From inside the project folder, in the VS Code terminal:

```bash
git init
git add .
git commit -m "Initial commit: Illegal Billboard Detection (YOLOv8)"
git branch -M main
```

Then create a new **empty** repository on GitHub (no README/license, since you already have files locally):
- Go to https://github.com/new
- Name it (e.g. `illegal-billboard-detection`)
- Leave it empty, click "Create repository"

GitHub will show you a remote URL. Connect and push:

```bash
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

If prompted for credentials and you haven't set up a Personal Access Token yet, GitHub no longer accepts your account password for `git push` — create one at https://github.com/settings/tokens and use it in place of your password, or set up the GitHub CLI (`gh auth login`) / SSH keys for a smoother experience.

## Notes

- `models/best.pt` (~6 MB) is small enough to commit directly to a normal GitHub repo (the limit is 100 MB per file). If you later retrain a much larger model, consider [Git LFS](https://git-lfs.com/).
- `outputs/` is excluded via `.gitignore` since it's regenerated every run — no need to version detection results.
- `venv/` is also excluded; anyone cloning the repo should create their own virtual environment using the steps in Section 2.
