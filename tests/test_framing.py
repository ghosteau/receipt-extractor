import pytest
from PIL import Image, ImageChops

from receipt_extractor.framing import find_receipt, frame
from tests.fakes import DARK, PAPER, photo, receipt


def shade(image: Image.Image, darkest: float) -> Image.Image:
    """Soft uneven light, darkest on one side."""
    ramp = Image.linear_gradient("L").rotate(90).resize(image.size)
    ramp = ramp.point(lambda v: int(255 * (darkest + (1 - darkest) * v / 255)))
    return ImageChops.multiply(image, Image.merge("RGB", (ramp, ramp, ramp)))


@pytest.mark.parametrize("tilt", [0, 3, -15])
def test_finds_the_whole_receipt_on_a_table(tilt):
    scene, (left, top, right, bottom) = photo(receipt(), tilt=tilt)
    box = find_receipt(scene)
    assert box is not None
    assert box[0] <= left and box[1] <= top and box[2] >= right and box[3] >= bottom, "part of the receipt is cut off"
    assert (box[2] - box[0]) * (box[3] - box[1]) < 1.35 * (right - left) * (bottom - top)


def test_finds_a_receipt_that_runs_off_the_edge_of_the_photo():
    scene, _ = photo(receipt((400, 1800)), at=(500, -100))
    box = find_receipt(scene)
    assert box is not None and box[0] <= 500 and box[2] >= 900
    assert (box[1], box[3]) == (0, scene.height)


def test_finds_it_under_uneven_light():
    scene, (left, top, right, bottom) = photo(receipt())
    box = find_receipt(shade(scene, 0.6))
    assert box is not None and box[0] <= left and box[2] >= right and box[1] <= top and box[3] >= bottom


@pytest.mark.parametrize(
    "scene",
    [
        pytest.param(receipt((800, 1600)), id="a scan with no background"),
        pytest.param(shade(receipt((800, 1600)), 0.45), id="a shadow across a scan is not the paper's edge"),
        pytest.param(photo(receipt(), background=(232, 232, 230))[0], id="white paper on a white counter"),
        pytest.param(Image.new("RGB", (1200, 1600), DARK), id="nothing there"),
        pytest.param(Image.new("RGB", (10, 10), "white"), id="tiny"),
        pytest.param(Image.new("RGB", (3000, 8), "white"), id="a sliver"),
    ],
)
def test_keeps_the_whole_photo_when_unsure(scene):
    assert find_receipt(scene) is None
    assert frame(scene).image is scene


def test_keeps_the_whole_photo_when_there_are_two_receipts():
    """One receipt torn or folded in two looks the same, so picking one could lose half the items."""
    scene, _ = photo(receipt((400, 1000)), at=(100, 300))
    scene.paste(receipt((400, 1000)), (900, 300))
    assert find_receipt(scene) is None


def test_frame_crops():
    scene, _ = photo(receipt())
    framed = frame(scene)
    assert framed.image.size[0] < 520 and framed.image.size[1] < 1150
    assert not framed.sideways


def test_paper_wider_than_it_is_tall_is_sideways():
    """Print runs across the narrow side of a receipt, so a wide one is lying on its side."""
    scene, _ = photo(receipt((400, 1000)).rotate(90, expand=True), at=(200, 500))
    assert frame(scene).sideways


def test_a_long_sideways_scan_is_sideways():
    assert frame(receipt((500, 1600)).rotate(90, expand=True)).sideways


def test_an_ordinary_wide_photo_is_not_called_sideways():
    """With no receipt found, a wide photo says nothing about which way up the receipt is."""
    assert not frame(Image.new("RGB", (1920, 1080), PAPER)).sideways
