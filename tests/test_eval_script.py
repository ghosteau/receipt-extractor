"""The comparison script, run with fake models."""

import importlib.util
from pathlib import Path

import pytest

from receipt_extractor.backends.base import BackendUnavailable, ReplyCutOff
from receipt_extractor.config import Settings
from tests.fakes import SAMPLE_OUTPUT, FakeBackend, image_bytes

SCRIPT = Path(__file__).parent.parent / "scripts" / "eval_models.py"


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location("eval_models", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_drafts_are_written_by_the_default_model(script):
    """--write-drafts uses the first model, so it has to be one that works without an account."""
    assert script.DEFAULT_MODELS[0] == Settings.model_fields["model_id"].default


@pytest.fixture
def run(script, tmp_path, monkeypatch):
    """Run the script on tmp_path with one fake backend per model name."""

    def _run(backends: dict[str, FakeBackend], *extra: str) -> int:
        for backend in backends.values():
            backend.unload = lambda: None
        monkeypatch.setattr(script, "create_backend", lambda settings: backends[settings.model_id])
        return script.main(["--data", str(tmp_path), "--models", *backends, *extra])

    return _run


def add_receipt(folder: Path, name: str = "a.png", answer: str | None = SAMPLE_OUTPUT, encoding="utf-8") -> None:
    (folder / name).write_bytes(image_bytes("PNG"))
    if answer is not None:
        (folder / name).with_suffix(".json").write_text(answer, encoding=encoding)


def row_for(output: str, model: str) -> list[str]:
    return next(line for line in output.splitlines() if line.startswith(f"{model} ")).split()


def test_scores_a_model_against_the_answers(run, tmp_path, capsys):
    add_receipt(tmp_path)
    assert run({"good": FakeBackend()}) == 0
    row = row_for(capsys.readouterr().out, "good")
    assert row[1] == "1" and row[3:] == ["100%"] * 7


def test_answers_saved_by_windows_notepad_can_be_read(run, tmp_path):
    add_receipt(tmp_path, encoding="utf-8-sig")
    assert run({"good": FakeBackend()}) == 0


@pytest.mark.parametrize("error", [ReplyCutOff("cut off"), BackendUnavailable("The GPU ran out of memory.")])
def test_a_receipt_the_model_fails_on_scores_zero(run, tmp_path, capsys, error):
    add_receipt(tmp_path)
    assert run({"bad": FakeBackend(generate_error=error)}) == 0
    captured = capsys.readouterr()
    assert row_for(captured.out, "bad")[3:] == ["0%"] * 7
    assert "a.png" in captured.out and str(error) in captured.out


def test_a_photo_that_cannot_be_opened_is_skipped_for_every_model(run, tmp_path, capsys):
    add_receipt(tmp_path)
    add_receipt(tmp_path, "broken.png")
    (tmp_path / "broken.png").write_bytes(b"not a photo")
    assert run({"good": FakeBackend()}) == 0
    captured = capsys.readouterr()
    assert row_for(captured.out, "good")[1] == "1"
    assert "broken.png" in captured.err


def test_one_model_failing_to_load_does_not_stop_the_others(run, tmp_path, capsys):
    add_receipt(tmp_path)
    assert run({"gated": FakeBackend(load_error=RuntimeError("No access")), "good": FakeBackend()}) == 1
    captured = capsys.readouterr()
    assert "gated" in captured.err and "No access" in captured.err
    assert row_for(captured.out, "good")[3:] == ["100%"] * 7


def test_each_row_is_printed_as_soon_as_its_model_finishes(run, tmp_path, capsys):
    add_receipt(tmp_path)
    seen = []

    class SecondModel(FakeBackend):
        def load(self):
            seen.append(capsys.readouterr().out)

    assert run({"first": FakeBackend(), "second": SecondModel()}) == 0
    assert row_for(seen[0], "first")


def test_two_photos_sharing_one_answer_file_are_refused(run, tmp_path, capsys):
    add_receipt(tmp_path, "a.png")
    add_receipt(tmp_path, "a.jpg")
    assert run({"good": FakeBackend()}) == 1
    err = capsys.readouterr().err
    assert "a.jpg" in err and "a.png" in err


def test_an_answer_with_a_mistake_in_it_is_named(run, tmp_path, capsys):
    add_receipt(tmp_path, answer='{"total": "abc"}')
    assert run({"good": FakeBackend()}) == 1
    assert "a.json" in capsys.readouterr().err


def test_heif_photos_are_included(script):
    assert ".heif" in script.PHOTO_SUFFIXES


def test_write_drafts_leaves_existing_answers_alone(run, tmp_path):
    add_receipt(tmp_path, "done.png")
    add_receipt(tmp_path, "new.png", answer=None)
    assert run({"good": FakeBackend()}, "--write-drafts") == 0
    assert (tmp_path / "new.draft.json").exists()
    assert not (tmp_path / "done.draft.json").exists()
