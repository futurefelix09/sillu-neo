"""Finds the number wheels in a photo of a whole meter. The PC does this part."""
import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label, uniform_filter

WIDTH, HEIGHT, EDGE = 24, 40, 2  # window size, and spare pixels on each side


def patch_box(rows, columns):
    """The box around a dark patch, as left, top, right, bottom in photo pixels.
    The outer 2% is left out, so a stray dark dot does not stretch the box."""
    (left, right), (top, bottom) = (np.percentile(v, (2, 98)) for v in (columns, rows))
    return np.array([left, top, right + 1, bottom + 1])


def cut_window(picture, box):
    """Cut one window out of a PIL picture. box: in photo pixels. Returns 44x28 pixels."""
    left, top, right, bottom = box
    w, h = picture.size
    px, py = (right - left) / WIDTH, (bottom - top) / HEIGHT  # photo pixels per pixel
    box = (left - EDGE * px, top - EDGE * py, right + EDGE * px, bottom + EDGE * py)
    box = (max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3]))
    return np.asarray(picture.resize((WIDTH + 2 * EDGE, HEIGHT + 2 * EDGE),
                                     Image.Resampling.BOX, box=box))


def find_wheels(grey, wheels=8):
    """The wheels are dark boxes on a bright plate, in a row with equal gaps.
    Returns (boxes, how many were really seen), or (None, 0). Boxes that were not
    seen are placed where the row says they should be."""
    grey = grey.astype(np.float32)
    around = uniform_filter(grey, 121)
    bright = np.percentile(grey, 99)
    patches, _ = label((grey < 0.62 * around) & (around > 0.35 * bright))
    boxes = []
    for number, (rows, columns) in enumerate(find_objects(patches), 1):
        high, wide = rows.stop - rows.start, columns.stop - columns.start
        if 45 <= high <= 130 and 20 <= wide <= 75 and 1.4 <= high / wide <= 3:
            y, x = np.nonzero(patches[rows, columns] == number)
            if len(y) > 0.4 * high * wide:
                boxes.append(patch_box(y + rows.start, x + columns.start))
    if len(boxes) < wheels // 2:
        return None, 0
    boxes = np.array(boxes)
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    size = np.median(boxes[:, 2:] - boxes[:, :2], axis=0)

    # Try every pair of boxes as wheel a and wheel b, and keep the row that explains most.
    best, chosen = (0, 0), None
    for i, first in enumerate(centres):
        for second in centres:
            for gaps in range(1, wheels):
                step = (second - first) / gaps
                if not 1.4 * size[0] < step[0] < 3.5 * size[0] or abs(step[1]) > 0.3 * step[0]:
                    continue
                for a in range(wheels - gaps):
                    row = first + step * (np.arange(wheels) - a)[:, None]
                    far = np.linalg.norm(centres[:, None] - row, axis=2)
                    near = far.min(axis=0)
                    seen = near < 0.2 * step[0]
                    if (seen.sum(), -near[seen].sum()) > best:
                        best, chosen = (seen.sum(), -near[seen].sum()), (far.argmin(axis=0), seen)
    if chosen is None or best[0] < 0.75 * wheels:
        return None, 0
    pick, seen = chosen
    place = np.flatnonzero(seen)
    line = [np.polyfit(place, centres[pick[seen], axis], 1) for axis in (0, 1)]
    result = []
    for wheel in range(wheels):
        if seen[wheel]:
            result.append(boxes[pick[wheel]])
        else:
            middle = np.array([np.polyval(fit, wheel) for fit in line])
            result.append(np.concatenate([middle - size / 2, middle + size / 2]))
    return np.array(result), int(best[0])


def white_window(picture, box):
    """For a black digit on white paper: cut out the paper and swap black and white,
    so it looks like all other wheels."""
    left, top, right, bottom = np.round(box).astype(int)
    grey = np.asarray(picture)[top:bottom, left:right].astype(np.float32)
    low, high = np.percentile(grey, (5, 95))
    patches, count = label(grey > (low + high) / 2)
    if count:
        size = np.bincount(patches.ravel())[1:]
        rows, columns = np.nonzero(patches == size.argmax() + 1)
        paper = patch_box(rows, columns)
        wide, high = (paper[2:] - paper[:2]) / (right - left, bottom - top)
        if wide > 0.55 and high > 0.6:  # otherwise the digit cut the paper in two
            box = paper + np.array([left, top, left, top])
    return 255 - cut_window(picture, box)


def cut_meter(picture, wheels=8, white=0):
    """All windows of one photo, left to right. white: how many wheels on the left are
    black on white. Returns (windows, how many wheels were really seen) or (None, 0)."""
    boxes, seen = find_wheels(np.asarray(picture), wheels)
    if boxes is None:
        return None, 0
    return np.array([(white_window if i < white else cut_window)(picture, box)
                     for i, box in enumerate(boxes)]), seen
