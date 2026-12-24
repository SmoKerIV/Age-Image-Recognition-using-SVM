import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from camera import read_frame
from dataset import load_samples, parse_name
from train import balance, train


@pytest.mark.parametrize("name, expected", [
    ("10000217_1981-05-05_2009", ("wiki-10000217", 28)),
    ("001A02", ("fgnet-001", 2)),
    ("001A43a", ("fgnet-001", 43)),
    ("holiday photo", None),
])
def test_parse_name(name, expected):
    assert parse_name(name) == expected


def test_impossible_ages_are_skipped(tmp_path):
    for name in ["1_1980-01-01_2010.jpg", "2_2010-01-01_2001.jpg",
                 "3_1424-01-01_2009.jpg", "cat.png", "notes.txt"]:
        (tmp_path / name).touch()
    samples, skipped = load_samples(tmp_path)
    assert [s.age for s in samples] == [30]
    assert skipped == {"unknown file name": 1, "impossible age": 2}


def test_scores_come_only_from_unseen_people():
    # Random features carry no age signal, but each person's photos are
    # identical. Any leak between train and test would look like skill.
    rng = np.random.default_rng(0)
    ids = np.repeat(np.arange(100), 4)
    people = np.array([f"wiki-{i}" for i in ids])
    features = rng.normal(size=(100, 16))[ids]
    ages = rng.integers(0, 80, 100)[ids]
    _, report = train(features, ages, people)
    assert report["train_images"] + report["test_images"] == 400
    scores = report["wiki"]
    assert scores["model"]["mean_error_years"] > 0.8 * scores["always_guess_median"]["mean_error_years"]


def test_balance_limits_common_ages_and_keeps_rare_ones():
    ages = np.array([25] * 500 + [70] * 3)
    rows = balance(ages, np.random.default_rng(0))
    assert len(set(rows)) == len(rows)
    assert (ages[rows] == 25).sum() == 200
    assert (ages[rows] == 70).sum() == 3


class SlowCamera:
    """Fails a few reads before the first picture, like a camera warming up."""

    def __init__(self, failures):
        self.failures = failures

    def read(self):
        if self.failures:
            self.failures -= 1
            return False, None
        return True, "frame"


def test_camera_waits_for_a_slow_first_frame():
    assert read_frame(SlowCamera(failures=3)) == "frame"


def test_camera_gives_up_when_no_frame_arrives():
    assert read_frame(SlowCamera(failures=1000), timeout=0.2) is None
