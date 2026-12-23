# Age estimation

Predicts the age of each face in a photo or on the webcam. This started as a
graduation project in early 2024. The original version is kept as it was on the
`main` branch; this branch is the updated one.

## How it works

1. **YuNet** finds the faces.
2. **SFace**, a pretrained face model, describes each face. We read one of its
   inner layers, because its final output keeps identity and drops most of the
   age.
3. **SVR**, a support vector machine that predicts a number instead of a
   category, turns that into an age.

The two pretrained models (about 39 MB) are downloaded from
[OpenCV Zoo](https://github.com/opencv/opencv_zoo) on the first run.

## Setup

You need Python 3.12 or newer with Tk.

```
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Use it

```
python app.py                  # choose a photo
python camera.py               # webcam, press q to quit
python camera.py --camera 1    # another webcam
```

## Train it

```
python train.py path/to/images [more/images ...]
```

This replaces `age_model.joblib` and prints the scores. File names must follow
one of these datasets:

- **WIKI**: `10000217_1981-05-05_2009.jpg` (person, birth date, photo year)
- **FG-NET**: `001A43a.JPG` (person, age)

The included model used `wiki_crop.tar` from the
[IMDB-WIKI page](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/), plus 746
small FG-NET faces recovered from the original saved model. Its authors offer
IMDB-WIKI for academic research only, so check the terms before any commercial
use. Training takes about 7 minutes on 4 cores.

Images with an age outside 0 to 100, no face, or more than one face are skipped. At most 200 images
per age are used, so that common ages don't drown out children and the elderly.

## Accuracy

Scores on WIKI photos of people the model never saw in training:

| | Average error | Within 5 years | Within 10 years |
|---|---|---|---|
| Original version | 15.1 years | 32% | 49% |
| This version | 6.2 years | 52% | 82% |
| Always guessing the median age | 12.8 years | 27% | 55% |

The original's scores come from its own held-out photos, so the two test sets
are not identical. WIKI ages also contain mistakes, which adds to every number.

| Age | Average error |
|---|---|
| 0-17 | 9.3 years on WIKI, 5.2 years on FG-NET |
| 18-29 | 5.7 years |
| 30-44 | 5.6 years |
| 45-59 | 6.4 years |
| 60-100 | 8.1 years |

Person ids were not stored with the recovered FG-NET faces, so people were
separated by face similarity there.

## Tests

```
pip install pytest
python -m pytest
```
