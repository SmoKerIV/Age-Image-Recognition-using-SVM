"""Train the age model and measure it on people it has never seen.

    python train.py path/to/images
"""
import argparse
import json
from pathlib import Path

import numpy as np
from joblib import dump
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from tqdm import tqdm

from dataset import MAX_AGE, MIN_AGE, load_samples
from faces import FaceReader, read_image
from predictor import MODEL_PATH


def extract(samples):
    """Return features, ages and people for images with exactly one face."""
    reader = FaceReader()
    features, ages, people = [], [], []
    skipped = {"unreadable image": 0, "no face": 0, "more than one face": 0}
    for sample in tqdm(samples, desc="Reading faces"):
        image = read_image(sample.path)
        if image is None:
            skipped["unreadable image"] += 1
            continue
        _, found = reader.read(image)
        if len(found) != 1:
            # With several faces we can't tell whose age the label is.
            skipped["more than one face" if len(found) else "no face"] += 1
            continue
        features.append(found[0])
        ages.append(sample.age)
        people.append(sample.person)
    return np.array(features), np.array(ages), np.array(people), skipped


def score(true_ages, predicted):
    errors = np.abs(true_ages - predicted)
    return {
        "mean_error_years": round(float(errors.mean()), 2),
        "within_5_years": round(float((errors <= 5).mean()), 3),
        "within_10_years": round(float((errors <= 10).mean()), 3),
    }


def train(features, ages, people):
    """Fit the regressor and return it with its scores on held-out people."""
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_rows, test_rows = next(split.split(features, ages, people))

    search = GridSearchCV(
        make_pipeline(StandardScaler(), SVR(cache_size=1000)),
        {"svr__C": [3, 10, 30, 100], "svr__gamma": [0.001, 0.003, 0.008]},
        scoring="neg_mean_absolute_error",
        cv=GroupKFold(3),
        n_jobs=-1,
    )
    search.fit(features[train_rows], ages[train_rows], groups=people[train_rows])

    predicted = np.clip(search.predict(features[test_rows]), MIN_AGE, MAX_AGE)
    guess = np.full(len(test_rows), np.median(ages[train_rows]))
    report = {
        "train_images": len(train_rows),
        "test_images": len(test_rows),
        "settings": search.best_params_,
        "model": score(ages[test_rows], predicted),
        "always_guess_median": score(ages[test_rows], guess),
    }
    return search.best_estimator_, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="folder of WIKI or FG-NET images")
    args = parser.parse_args()
    if not args.images.is_dir():
        parser.error(f"{args.images} is not a folder")

    samples, skipped = load_samples(args.images)
    if not samples:
        parser.error(f"no labelled images in {args.images}; skipped: {skipped}")
    features, ages, people, unread = extract(samples)
    if len(set(people)) < 10:
        parser.error(f"only {len(set(people))} usable people, need at least 10")

    model, report = train(features, ages, people)
    report["skipped"] = {**skipped, **unread}
    dump({"model": model, "report": report}, MODEL_PATH, compress=3)
    print(json.dumps(report, indent=2))
    print(f"Saved {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
