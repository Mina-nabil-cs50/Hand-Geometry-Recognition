# Hand Geometry Recognition

Recognize people from the shape of their hand. Register trusted people from hand photos, then check a new photo to see who it is, or reject it as unknown. The app shows FAR, FRR, EER and other metrics, and the decision threshold can be changed live.

Built for a Biometrics course project.

<img width="1112" height="672" alt="image" src="https://github.com/user-attachments/assets/b424d4c9-1329-412b-9984-9d642a0f5d7f" />


## Features

- Enroll people from photos (3 or more per person)
- Check a single photo or a whole folder
- Accepts the closest registered person, or rejects the hand as **unknown**
- Threshold slider with instant updates
- Evaluation with FAR, FRR, EER, accuracy, precision, recall, confusion matrix and a FAR/FRR graph
- Saves per-image results to CSV

## How it works

1. **Preprocess:** resize to a 256 × 256 canvas, keeping the aspect ratio
2. **Segment:** skin-guided GrabCut cuts the hand out of the background; the largest outline is the hand
3. **Features:** 8 shape measurements: area, perimeter, aspect ratio, circularity, solidity, extent, number of finger gaps, deepest finger gap
4. **Template:** the average feature vector of a person's enrollment photos
5. **Match:** features are standardized, then the Euclidean distance to every template is computed; the closest person is accepted if the distance is below the threshold

## Project structure

```
hand-geometry-recognition/
├── gui.py               # The app window (run this)
├── hand_geometry.py     # Recognition code: pipeline, templates, matching, evaluation
├── requirements.txt
├── data/
│   ├── enroll/          # One folder per person: enroll/Ahmed/1.jpg, 2.jpg, 3.jpg
│   └── inputs/          # Test photos, one folder per label (see below)
├── templates/           # templates.json is created here automatically
├── results/             # evaluation_results.csv is saved here
└── notebooks/           # Original research notebook (optional)
```

## Setup

```bash
git clone https://github.com/<Mina-nabil-cs50>/hand-geometry-recognition.git
cd hand-geometry-recognition
pip install -r requirements.txt
python gui.py
```

Requires Python 3.9 or newer.

## Usage

**1. Add photos**

```
data/
├── enroll/
│   ├── Ahmed/        # 3 photos of Ahmed
│   └── Sara/         # 3 photos of Sara
└── inputs/
    ├── Ahmed/        # different photos of Ahmed (genuine tests)
    ├── Sara/
    └── unknown/      # people who are NOT enrolled (impostor tests)
```

Folder names must match exactly between `enroll` and `inputs`. Never test with the same photos you enrolled with.

**2. Run the app** with `python gui.py`

- **Rebuild all from data/enroll folders** registers everyone
- **Evaluate labeled inputs** runs all test photos and shows FAR, FRR and the graph
- Move the **threshold** slider to see how FAR and FRR change; **Use EER threshold** jumps to the point where FAR = FRR
- **Check one image** tests a single photo and shows the outline and result
<img width="625" height="153" alt="image" src="https://github.com/user-attachments/assets/2748708e-fc91-4b7a-836f-c081c519f23a" />

## Metrics

| Metric | Meaning |
|---|---|
| **FAR** | Unknown people wrongly accepted ÷ all unknown test photos |
| **FRR** | Registered people rejected or mixed up ÷ all genuine test photos |
| **EER** | Error rate where FAR = FRR (lower is better) |
| Accuracy, Precision, Recall | Calculated from the confusion matrix (TP, FN, FP, TN) |

A lower threshold is stricter: FAR goes down and FRR goes up.

<img width="483" height="570" alt="image" src="https://github.com/user-attachments/assets/15ed1b3f-25fa-4b76-be4b-868274040128" />

<img width="457" height="245" alt="image" src="https://github.com/user-attachments/assets/428b1100-8402-415b-86dc-98a5c5a7f9fe" />

## Results

| Metric | Dataset test | Own photos |
|---|---|---|
| FAR | [ ]% | [ ]% |
| FRR | [ ]% | [ ]% |
| EER | [ ]% | [ ]% |
| Accuracy | [ ]% | [ ]% |
<img width="457" height="245" alt="image" src="https://github.com/user-attachments/assets/30da0cea-40fe-48f6-853f-5c27737f07a2" />


## Photo tips

- Same hand every time (left palm), flat, fingers slightly spread
- Plain, dark, matte background with no shadows
- Same camera distance for every photo (area and perimeter are measured in pixels)
- Leave a small gap around the hand so it doesn't touch the edge of the photo
- Take 3 photos to enroll and 2 different ones to test each person

## Dataset

Evaluated on the **11K Hands** dataset (palmar left images only):

> M. Afifi, "11K Hands: Gender recognition and biometric identification using a large dataset of hand images," *Multimedia Tools and Applications*, vol. 78, pp. 20835–20854, 2019. DOI: 10.1007/s11042-019-7424-8
> https://sites.google.com/view/11khands

The dataset is not included in this repository. Follow its terms of use on the project page.

## Limitations

- Area and perimeter depend on camera distance
- Needs a plain background
- Small test sets give rough estimates
- Finger-by-finger measurements (for example with MediaPipe hand landmarks) would be more distinctive
- 
for example here we had a background leak in the image because the background had shadow and it wasnt a good image 
<img width="277" height="319" alt="image" src="https://github.com/user-attachments/assets/9863a2e3-4e29-4e85-8f05-50a21ddad2f1" />


## Privacy

Hand photos and templates are biometric data. `.gitignore` keeps everything inside `data/`, `templates/` and `results/` out of the repository, so only the code is uploaded.
