# Age estimation

Predicts the age of each face in a photo or on the webcam. This started as a
graduation project in early 2024. The original version is kept as it was on the
`main` branch; this branch is the updated one.

## How it works

1. **YuNet** finds the faces.
2. **SFace**, a pretrained face model, turns each face into 128 numbers.
3. **SVR**, a support vector machine that predicts a number instead of a
   category, turns those into an age.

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
python train.py path/to/images
```

This replaces `age_model.joblib` and prints the scores. File names must follow
one of these datasets:

- **WIKI**: `10000217_1981-05-05_2009.jpg` (person, birth date, photo year)
- **FG-NET**: `001A43a.JPG` (person, age)

Images with an age outside 0 to 100, no face, or more than one face are skipped.

## Accuracy

The scores come from people the model never saw in training.

| | Average error | Within 5 years |
|---|---|---|
| Original method (linear SVC on pixels) | 9.5 years | 51% |
| This version | 4.7 years | 71% |
| Always guessing the median age | 8.5 years | 40% |

The included `age_model.joblib` is a **starter model**. The original images were
not available, so it was trained and tested on 746 small grayscale FG-NET faces
recovered from the original saved model. Person ids were not stored there, so
people were separated by face similarity. Most of those faces are children and
teenagers, so expect it to guess too young for adults until it is retrained on
the full dataset.

## Tests

```
pip install pytest
python -m pytest
```
