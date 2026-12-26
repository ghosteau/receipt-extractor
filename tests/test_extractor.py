import json
import threading
import time
from decimal import Decimal

import pytest
from PIL import Image

from receipt_extractor.backends.base import BackendUnavailable, ReplyCutOff
from receipt_extractor.extractor import ExtractionError, Extractor, ExtractorBusy
from tests.fakes import SAMPLE_OUTPUT, FakeBackend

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
