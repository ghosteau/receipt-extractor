import json
import threading
from decimal import Decimal

import pytest
from PIL import Image

from receipt_extractor.backends.base import BackendUnavailable
from receipt_extractor.extractor import ExtractionError, Extractor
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
