"""Train the age model and measure it on people it has never seen.

    python train.py path/to/images [more/images ...]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from joblib import Parallel, delayed, dump
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from tqdm import tqdm

from dataset import MAX_AGE, MIN_AGE, load_samples
from faces import FaceReader, read_image
from predictor import MODEL_PATH

# Chosen on a validation part of the WIKI training people.
MAX_IMAGES_PER_AGE = 200
COMPONENTS = 256
AGE_GROUPS = [(0, 17), (18, 29), (30, 44), (45, 59), (60, MAX_AGE)]


def read_faces(samples):
    """Return a feature row, or the reason it was skipped, for each sample."""
    cv2.setNumThreads(1)  # the work is already split across processes
    reader = FaceReader()
    rows = []
    for sample in samples:
        image = read_image(sample.path)
        if image is None:
            rows.append("unreadable image")
            continue
        _, found = reader.read(image)
        if len(found) == 1:
            rows.append(found[0])
        else:
            # With several faces we can't tell whose age the label is.
            rows.append("more than one face" if len(found) else "no face")
    return rows


def extract(samples):
    """Return features, ages and people for images with exactly one face."""
    FaceReader()  # download the models once, before the processes start
    batches = [samples[i:i + 200] for i in range(0, len(samples), 200)]
    results = Parallel(n_jobs=-1, return_as="generator")(
        delayed(read_faces)(batch) for batch in batches
    )
    features, ages, people = [], [], []
    skipped = Counter()
    for batch, rows in zip(batches, tqdm(results, total=len(batches), desc="Reading faces")):
        for sample, row in zip(batch, rows):
            if isinstance(row, str):
                skipped[row] += 1
            else:
                features.append(row)
                ages.append(sample.age)
                people.append(sample.person)
    return np.array(features), np.array(ages), np.array(people), dict(skipped)


def score(true_ages, predicted):
    errors = np.abs(true_ages - predicted)
    return {
        "mean_error_years": round(float(errors.mean()), 2),
        "within_5_years": round(float((errors <= 5).mean()), 3),
        "within_10_years": round(float((errors <= 10).mean()), 3),
    }


def balance(ages, rng):
    """Pick rows so that common ages don't drown out children and the elderly."""
    order = rng.permutation(len(ages))
    rows = [order[ages[order] == age][:MAX_IMAGES_PER_AGE] for age in np.unique(ages)]
    return np.concatenate(rows)


def train(features, ages, people):
    """Fit the regressor and return it with its scores on held-out people."""
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    all_train_rows, test_rows = next(split.split(features, ages, people))
    train_rows = all_train_rows[balance(ages[all_train_rows], np.random.default_rng(42))]

    model = make_pipeline(
        StandardScaler(),
        PCA(min(COMPONENTS, len(train_rows), features.shape[1]), random_state=42),
        SVR(C=30, gamma=0.6 / features.shape[1], cache_size=1000),
    )
    model.fit(features[train_rows], ages[train_rows])

    true_ages = ages[test_rows]
    predicted = np.clip(model.predict(features[test_rows]), MIN_AGE, MAX_AGE)
    all_datasets = np.array([person.split("-")[0] for person in people])
    datasets = all_datasets[test_rows]
    report = {"train_images": len(train_rows), "test_images": len(test_rows)}
    for name in np.unique(datasets):
        rows = datasets == name
        same = all_train_rows[all_datasets[all_train_rows] == name]
        guess = np.median(ages[same]) if len(same) else np.median(ages[all_train_rows])
        groups = {}
        for low, high in AGE_GROUPS:
            group = rows & (true_ages >= low) & (true_ages <= high)
            if group.any():
                groups[f"{low}-{high}"] = {
                    "images": int(group.sum()), **score(true_ages[group], predicted[group])
                }
        report[str(name)] = {
            "model": score(true_ages[rows], predicted[rows]),
            "always_guess_median": score(true_ages[rows], guess),
            "by_age": groups,
        }
    return model, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+", help="folders of WIKI or FG-NET images")
    args = parser.parse_args()
    samples, skipped = [], Counter()
    for folder in args.images:
        if not folder.is_dir():
            parser.error(f"{folder} is not a folder")
        found, ignored = load_samples(folder)
        samples += found
        skipped.update(ignored)
    if not samples:
        parser.error(f"no labelled images found; skipped: {dict(skipped)}")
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
