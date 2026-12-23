"""Read ages and person ids from the file names of the supported datasets."""
import re
from pathlib import Path
from typing import NamedTuple

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MIN_AGE = 0
MAX_AGE = 100

# WIKI: 10000217_1981-05-05_2009.jpg (person, birth date, year of the photo)
WIKI_NAME = re.compile(r"^(\d+)_(\d{4})-\d{1,2}-\d{1,2}_(\d{4})$")
# FG-NET: 001A43a.JPG (person, age, optional letter)
FGNET_NAME = re.compile(r"^(\d+)A(\d{2})[a-z]?$", re.IGNORECASE)


class Sample(NamedTuple):
    path: Path
    person: str
    age: int


def parse_name(stem):
    """Return (person, age), or None when the name matches no known dataset."""
    match = WIKI_NAME.match(stem)
    if match:
        person, birth_year, photo_year = match.groups()
        return f"wiki-{person}", int(photo_year) - int(birth_year)
    match = FGNET_NAME.match(stem)
    if match:
        return f"fgnet-{match.group(1)}", int(match.group(2))
    return None


def load_samples(folder):
    """Find every labelled image under folder.

    Returns the usable samples and a count of what was skipped, by reason.
    """
    samples = []
    skipped = {"unknown file name": 0, "impossible age": 0}
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        parsed = parse_name(path.stem)
        if parsed is None:
            skipped["unknown file name"] += 1
            continue
        person, age = parsed
        if not MIN_AGE <= age <= MAX_AGE:
            skipped["impossible age"] += 1
            continue
        samples.append(Sample(path, person, age))
    return samples, skipped
