"""Finds the receipt in a photo, so the model spends its limited detail on print and not on the table.

Ordinary image processing, with no AI model involved, so it takes a fraction of a second on any computer.

Cutting off part of a receipt is far worse than leaving some table in. So this looks for the
sheet of paper, not for the print, and keeps the whole photo whenever it isn't sure.
"""

from typing import NamedTuple

import numpy as np
from PIL import Image, ImageFilter

# The photo is studied as a coarse grid: at most GRID squares along its longer side.
GRID = 160
SQUARE = 8  # pixels along one side of a grid square, in the shrunken photo

# Paper is brighter than its surroundings and has little color.
MAX_COLOR = 0.35
# Print is clearly darker than the paper around it.
PRINT_DARKNESS = 0.72
# Papers that touch only along a strip narrower than twice this many squares count as separate.
SEPARATION = 3

# When to trust the sheet that was found. On 1,000 made-up scenes that weren't used to choose these
# numbers, 557 were cropped, 442 kept whole, and 1 lost part of its receipt.
MIN_SHARP_EDGE = 0.9  # share of its outline where brightness drops suddenly; a shadow fades instead
EDGE_DROP = 0.88
MAX_PRINT_ELSEWHERE = 0.5  # print on other paper, compared with print on this sheet
MIN_AREA, MAX_AREA = 0.04, 0.85  # share of the photo; above the maximum there's nothing to gain
MIN_FILL = 0.55  # share of its box that the sheet covers
MIN_PRINT = 0.015  # share of the sheet that is print
MARGIN = 0.015  # of the photo's longer side, kept around the sheet

# A receipt is long and narrow, with print across the narrow side. An uncropped photo has to be
# wider than any camera makes them before its shape says anything about the receipt.
SIDEWAYS_CROP = 1.5
SIDEWAYS_PHOTO = 2.4

Box = tuple[int, int, int, int]


class Framed(NamedTuple):
    """A photo made ready for the model.

    Attributes:
        image: The photo, cropped to the receipt if one was found for certain.
        sideways: True if the receipt looks like it's lying on its side.
    """

    image: Image.Image
    sideways: bool


def frame(image: Image.Image) -> Framed:
    """Crop a photo to its receipt, and notice if the receipt is sideways.

    Args:
        image: The photo, as returned by `receipt_extractor.images.load_image`.
    """
    box = find_receipt(image)
    if box is None:
        return Framed(image, image.width >= SIDEWAYS_PHOTO * image.height)
    cropped = image.crop(box)
    return Framed(cropped, cropped.width >= SIDEWAYS_CROP * cropped.height)


def find_receipt(image: Image.Image) -> Box | None:
    """Find the one sheet of printed paper in a photo.

    Returns:
        Its box as (left, top, right, bottom), with a small margin. None if there's no clear answer
        or nothing to gain, as with a scan, a receipt on a white counter, or two receipts.
    """
    shrink = min(1.0, GRID * SQUARE / max(image.size))
    small = image.convert("RGB").resize(
        (max(1, round(image.width * shrink)), max(1, round(image.height * shrink))), Image.Resampling.BOX
    )
    if min(small.size) < 10 * SQUARE:
        return None
    brightness, color, printed = _measure(small)

    paper = (brightness > _split_point(brightness)) & (color < MAX_COLOR)
    # Shrinking the paper before grouping it breaks thin bridges between sheets that barely touch.
    groups = _groups(_shrink(paper, SEPARATION))
    if not groups:
        return None
    core = max(groups, key=lambda group: printed[group].sum())
    if not _has_sharp_edge(brightness, _grow(core, SEPARATION) & paper):
        return None

    sheet = _grow(core, SEPARATION + 1)
    rows, columns = np.nonzero(sheet)
    top, bottom, left, right = rows.min(), rows.max() + 1, columns.min(), columns.max() + 1
    area = (bottom - top) * (right - left) / sheet.size
    print_here, print_elsewhere = printed[sheet].sum(), printed[paper & ~sheet].sum()
    if (
        not MIN_AREA <= area <= MAX_AREA
        or sheet[top:bottom, left:right].mean() < MIN_FILL
        or print_here < MIN_PRINT * sheet.sum()
        or print_elsewhere > MAX_PRINT_ELSEWHERE * print_here
    ):
        return None

    scale, margin = SQUARE / shrink, MARGIN * max(image.size)
    # The grid leaves out a last partial square, so a sheet that reaches the end of it reaches the photo's edge.
    return (
        max(0, int(left * scale - margin)),
        max(0, int(top * scale - margin)),
        image.width if right == sheet.shape[1] else min(image.width, int(right * scale + margin)),
        image.height if bottom == sheet.shape[0] else min(image.height, int(bottom * scale + margin)),
    )


def _measure(small: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each grid square: the paper's brightness (0-255), how colorful it is (0-1), and the share that is print."""
    # Taking the brightest pixel nearby wipes out print and leaves the paper behind it.
    blank = small.reduce(SQUARE // 2).filter(ImageFilter.MaxFilter(5))
    rgb = np.asarray(blank.reduce(2), np.float64)
    brightness = rgb.max(axis=2)
    color = (brightness - rgb.min(axis=2)) / np.maximum(brightness, 1)

    gray = small.convert("L")
    behind = blank.convert("L").filter(ImageFilter.BoxBlur(1)).resize(gray.size, Image.Resampling.BILINEAR)
    dark = np.asarray(gray, np.float64) < PRINT_DARKNESS * np.asarray(behind, np.float64)

    height, width = small.height // SQUARE, small.width // SQUARE
    squares = dark[: height * SQUARE, : width * SQUARE].reshape(height, SQUARE, width, SQUARE)
    return brightness[:height, :width], color[:height, :width], squares.mean(axis=(1, 3))


def _split_point(brightness: np.ndarray) -> float:
    """The brightness that best separates a light group from a dark one (Otsu's method)."""
    counts, edges = np.histogram(brightness, bins=64, range=(0, 256))
    middles = (edges[:-1] + edges[1:]) / 2
    below, total = counts.cumsum(), counts.sum()
    sum_below = (counts * middles).cumsum()
    both = (below > 0) & (below < total)
    if not both.any():
        return 0.0
    spread = np.zeros(len(counts))
    spread[both] = (sum_below[-1] * below[both] / total - sum_below[both]) ** 2 / (below[both] * (total - below[both]))
    return float(edges[spread.argmax() + 1])


def _window_sum(values: np.ndarray, reach: int) -> np.ndarray:
    """Add up each square and its neighbors, up to `reach` squares away in every direction."""
    sums = np.pad(values.astype(np.float64), ((reach + 1, reach), (reach + 1, reach))).cumsum(axis=0).cumsum(axis=1)
    size = 2 * reach + 1
    return sums[size:, size:] - sums[:-size, size:] - sums[size:, :-size] + sums[:-size, :-size]


def _grow(mask: np.ndarray, reach: int) -> np.ndarray:
    return _window_sum(mask, reach) > 0.5


def _shrink(mask: np.ndarray, reach: int) -> np.ndarray:
    # The photo's border doesn't eat into the paper: a receipt often runs off the edge of a photo.
    return ~_grow(~mask, reach)


def _groups(mask: np.ndarray) -> list[np.ndarray]:
    """Split a mask into its connected pieces, each as a mask of its own."""
    left = mask.copy()
    groups = []
    for start in zip(*np.nonzero(mask), strict=True):
        if not left[start]:
            continue
        group = np.zeros_like(mask)
        left[start] = False
        waiting = [start]
        while waiting:
            row, column = waiting.pop()
            group[row, column] = True
            for near in ((row + 1, column), (row - 1, column), (row, column + 1), (row, column - 1)):
                if 0 <= near[0] < mask.shape[0] and 0 <= near[1] < mask.shape[1] and left[near]:
                    left[near] = False
                    waiting.append(near)
        groups.append(group)
    return groups


def _has_sharp_edge(brightness: np.ndarray, sheet: np.ndarray, reach: int = 3) -> bool:
    """True if brightness drops suddenly around nearly all of the sheet.

    That's what tells paper on a table from the lit half of a page with a shadow across it.
    """
    rim = _grow(sheet, 1) & ~sheet
    if not rim.any():
        return False  # it fills the photo
    inside = _window_sum(brightness * sheet, reach)[rim] / _window_sum(sheet, reach)[rim]
    outside = _window_sum(brightness * ~sheet, reach)[rim] / _window_sum(~sheet, reach)[rim]
    return float((outside < EDGE_DROP * inside).mean()) >= MIN_SHARP_EDGE
