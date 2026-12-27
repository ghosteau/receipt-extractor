import json
import threading
import time
from decimal import Decimal

import pytest
from PIL import Image

from receipt_extractor.backends.base import BackendUnavailable, DeadlineExceeded, ReplyCutOff
from receipt_extractor.extractor import ExtractionError, Extractor, ExtractorBusy
from tests.fakes import SAMPLE_OUTPUT, FakeBackend, photo, receipt

IMG = Image.new("RGB", (10, 10))


def test_returns_receipt_with_math_warnings():
    bad_total = json.dumps(json.loads(SAMPLE_OUTPUT) | {"total": "9.99"})
    r = Extractor(FakeBackend([bad_total])).extract(IMG)
    assert r.warnings == ["Subtotal plus tax is 3.17 but the receipt's total is 9.99."]


def test_parse_warnings_come_before_math_warnings():
    data = json.loads(SAMPLE_OUTPUT) | {"total": "abc"}
    r = Extractor(FakeBackend([json.dumps(data)])).extract(IMG)
    assert r.warnings == ["Couldn't read total; left blank.", "Couldn't read the receipt's total."]


def test_retries_once_after_unparseable_output():
    backend = FakeBackend(["sorry, can't help", SAMPLE_OUTPUT])
    assert Extractor(backend).extract(IMG).total == Decimal("3.17")
    assert backend.calls == 2


def test_gives_up_after_two_bad_outputs():
    backend = FakeBackend(["nope"])
    with pytest.raises(ExtractionError):
        Extractor(backend).extract(IMG)
    assert backend.calls == 2


def test_backend_unavailable_propagates():
    with pytest.raises(BackendUnavailable):
        Extractor(FakeBackend(generate_error=BackendUnavailable("down"))).extract(IMG)


def test_not_a_receipt_returns_blank_receipt_with_warnings():
    r = Extractor(FakeBackend(["{}"])).extract(IMG)
    assert r.total is None
    assert "Couldn't read any items." in r.warnings
    assert "Couldn't read the receipt's total." in r.warnings


def test_concurrent_extractions_run_one_at_a_time():
    backend = FakeBackend(delay=0.2)
    ex = Extractor(backend)
    threads = [threading.Thread(target=ex.extract, args=(IMG,)) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert backend.calls == 2 and backend.max_concurrent == 1


def test_waiting_for_the_lock_gives_up_at_the_deadline():
    backend = FakeBackend(delay=0.5)
    ex = Extractor(backend)
    first = threading.Thread(target=ex.extract, args=(IMG,))
    first.start()
    time.sleep(0.1)  # let the first extraction take the lock
    started = time.monotonic()
    with pytest.raises(ExtractorBusy):
        ex.extract(IMG, deadline=time.monotonic() + 0.1)
    assert time.monotonic() - started < 0.35
    first.join()
    assert backend.calls == 1


def test_no_retry_after_the_deadline():
    backend = FakeBackend(["nope"], delay=0.2)
    with pytest.raises(ExtractionError):
        Extractor(backend).extract(IMG, deadline=time.monotonic() + 0.1)
    assert backend.calls == 1


def test_deadline_is_passed_to_the_backend():
    backend = FakeBackend()
    deadline = time.monotonic() + 60
    Extractor(backend).extract(IMG, deadline=deadline)
    assert backend.deadlines == [deadline]


def test_cut_off_reply_is_not_retried():
    backend = FakeBackend(generate_error=ReplyCutOff("cut off"))
    with pytest.raises(ReplyCutOff):
        Extractor(backend).extract(IMG)
    assert backend.calls == 1


def test_retry_tells_the_model_what_went_wrong():
    """Models are run without randomness, so repeating the same prompt repeats the same reply."""
    backend = FakeBackend(["sorry, can't help", SAMPLE_OUTPUT])
    Extractor(backend).extract(IMG)
    first, second = backend.prompts
    assert first != second and second.startswith(first)


SIDEWAYS_WARNING = "The photo looks sideways, so this may be wrong. Turn it upright and try again."


def table_photo(sideways=False):
    paper = receipt((400, 1000))
    return photo(paper.rotate(90, expand=True), at=(200, 500))[0] if sideways else photo(paper)[0]


def test_the_model_is_shown_just_the_receipt():
    backend = FakeBackend()
    Extractor(backend).extract(table_photo())
    assert backend.calls == 1 and backend.images[0].width < 520


def test_cropping_can_be_turned_off():
    backend, scene = FakeBackend(), table_photo(sideways=True)
    Extractor(backend, auto_crop=False).extract(scene)
    assert backend.calls == 1 and backend.images[0] is scene


@pytest.mark.parametrize("answers, chosen", [(["top", "bottom"], 0), (["Bottom.", " Top.\n"], 1)])
def test_a_sideways_receipt_is_turned_the_way_the_model_says_is_up(answers, chosen):
    backend = FakeBackend([*answers, SAMPLE_OUTPUT])
    result = Extractor(backend).extract(table_photo(sideways=True))
    assert backend.images[2] is backend.images[chosen]
    assert backend.images[2].height > backend.images[2].width
    assert result.warnings == []


@pytest.mark.parametrize("answers", [["left", "right"], ["top", "top"], ["", "I can't tell."]])
def test_a_sideways_receipt_is_left_alone_with_a_warning_when_the_model_cannot_tell(answers):
    backend = FakeBackend([*answers, SAMPLE_OUTPUT])
    result = Extractor(backend).extract(table_photo(sideways=True))
    assert backend.images[2].width > backend.images[2].height
    assert result.warnings == [SIDEWAYS_WARNING]


@pytest.mark.parametrize("error", [ReplyCutOff("rambling"), DeadlineExceeded("slow")])
def test_a_model_that_rambles_when_asked_which_way_is_up_still_reads_the_receipt(error):
    class Rambler(FakeBackend):
        def generate(self, image, prompt, *, deadline=None):
            reply = super().generate(image, prompt, deadline=deadline)
            if self.calls <= 2:
                raise error
            return reply

    backend = Rambler()
    result = Extractor(backend).extract(table_photo(sideways=True), deadline=time.monotonic() + 300)
    assert result.warnings == [SIDEWAYS_WARNING]
    assert max(backend.deadlines[:2]) < time.monotonic() + 31, "the question may not use up the receipt's time"
    assert backend.deadlines[2] > time.monotonic() + 200


def test_asking_which_way_is_up_still_waits_its_turn(monkeypatch):
    """The question's own short limit covers the answer, not the wait for another receipt."""
    monkeypatch.setattr("receipt_extractor.extractor.QUESTION_LIMIT_S", 0.05)
    backend = FakeBackend(["top", "bottom", SAMPLE_OUTPUT])
    extractor = Extractor(backend)
    extractor._lock.acquire()
    threading.Timer(0.3, extractor._lock.release).start()
    assert extractor.extract(table_photo(sideways=True)).warnings == []
