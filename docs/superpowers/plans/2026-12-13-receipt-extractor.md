# Receipt Extractor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An HTTP API (plus a small CLI) that turns a receipt photo into validated receipt JSON, using a Western open-weights vision model on whatever compute the person running it chooses.

**Architecture:** A FastAPI app hands each upload to an `Extractor`. The `Extractor` asks a pluggable `Backend` (in-process Hugging Face `transformers`, or any OpenAI-compatible server) to turn image plus prompt into text. It then parses that text into Pydantic models and adds math-check warnings in code. Settings come from environment variables or `.env`. The ML libraries are imported only inside the local backend, so tests and remote-only users never need PyTorch.

**Tech Stack:** Python 3.12, FastAPI, Uvicorn, Pydantic v2, pydantic-settings, Pillow, pillow-heif, httpx, pytest; optional extra `local`: torch (CUDA build), transformers, accelerate, bitsandbytes.

**Spec:** `docs/superpowers/specs/2026-12-13-receipt-extractor-design.md`

## Global Constraints

- Python 3.12, virtualenv at `.venv`. "Run" commands below use `.venv\Scripts\python` (this is a Windows machine).
- No models from Chinese labs anywhere: not as defaults, README examples, or recommendations. That rules out Qwen, DeepSeek, GLM, InternVL, MiniCPM, Yi and similar.
- Default model `meta-llama/Llama-3.2-11B-Vision-Instruct`; the comparison model is `google/gemma-3-12b-it`.
- Money is `Decimal` end to end, never float arithmetic, and is serialized as a 2-decimal string (`"3.49"`).
- Only the last 4 card digits are ever stored, returned or logged.
- The environment variable names are exactly: `BACKEND`, `MODEL_ID`, `DEVICE`, `QUANTIZATION`, `HF_TOKEN`, `MAX_NEW_TOKENS`, `REMOTE_BASE_URL`, `REMOTE_MODEL`, `REMOTE_API_KEY`, `MAX_UPLOAD_MB`, `EXTRACT_TIMEOUT_S`, `HOST`, `PORT`.
- `torch`, `transformers` and `bitsandbytes` are imported only inside functions of `backends/local.py` (and `scripts/eval_models.py`), never at module top level elsewhere.
- Unit tests never download a model, never need a GPU, and never touch the network.
- Secrets never enter the repo. `.env` and `eval/` are gitignored.
- Every commit message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Decisions this plan makes that the spec left open

- A receipt with only a date gives `purchased_at` as `"2026-12-13"`; with a time it is `"2026-12-13T14:32:00"`.
- Images are downscaled only above 8 megapixels (a pixel cap, not a longest-side cap), so tall receipts keep their resolution.
- The model loads in a background thread at startup. `/health` reports `loading`, `ready` or `error`, and extraction returns 503 until the model is ready.
- The model returning no usable JSON twice gives a 422 ("Couldn't read a receipt from this image…").
- The server binds to `127.0.0.1` by default. Phone use on home Wi-Fi requires setting `HOST=0.0.0.0`.
- Extractions run one at a time (a lock in `Extractor`), so two uploads can't both load the GPU.

## Review Focus

1. **Long grocery receipts** (tall photos, 1:4 or 1:6). They must keep full resolution, not be shrunk until the text is unreadable. Test: Task 4 `test_tall_receipt_keeps_full_resolution`.
2. **Two uploads at the same moment on one GPU.** The second waits instead of both running and running out of GPU memory. Test: Task 5 `test_concurrent_extractions_run_one_at_a_time`.
3. **Model writes money as JSON numbers, with `$` or `,`, or with a trailing minus/parentheses for discounts.** The value must still parse exactly. Tests: Task 1 `test_money_*`.
4. **A photo that isn't a receipt** (or is blank). Expect a 200 with null fields and plain warnings, not a crash or a 500. Test: Task 5 `test_not_a_receipt_returns_blank_receipt_with_warnings`.
5. **Phone uploads with a generic `application/octet-stream` type** (common for HEIC). These must still be accepted by decoding the bytes. Test: Task 4 `test_octet_stream_content_type_is_accepted`.

---

### Task 1: Project scaffold and receipt schema

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/receipt_extractor/__init__.py`, `src/receipt_extractor/schema.py`, `tests/__init__.py`, `tests/test_schema.py`

**Interfaces:**
- Produces, in `receipt_extractor.schema`:
  - `class Category(StrEnum)`, with values `produce, dairy, meat_seafood, bakery, pantry, frozen, beverages, snacks, alcohol, household, personal_care, discount, other`.
  - `Merchant(name: str|None, address: str|None, phone: str|None)`
  - `Item(description: str|None, quantity: Decimal|None, unit_price: Decimal|None, total: Decimal|None, category: Category|None)`
  - `Payment(method: str|None, card_last4: str|None)`
  - `Receipt(merchant: Merchant, purchased_at: str|None, currency: str|None, items: list[Item], subtotal: Decimal|None, tax: Decimal|None, total: Decimal|None, payment: Payment, warnings: list[str])`
  - Every field defaults to `None`, except `items=[]`, `warnings=[]`, and `merchant`/`payment`, which default to empty instances.

- [ ] **Step 1: Scaffold the project.**
  - `pyproject.toml`:
    - Build: hatchling, package `src/receipt_extractor`, `requires-python = ">=3.12"`.
    - Dependencies: `fastapi>=0.115`, `uvicorn[standard]>=0.30`, `pydantic>=2.8`, `pydantic-settings>=2.4`, `python-multipart>=0.0.9`, `pillow>=10.1`, `pillow-heif>=0.18`, `httpx>=0.27`.
    - Extras: `local = ["torch>=2.5", "transformers>=4.50", "accelerate>=1.0", "bitsandbytes>=0.45; sys_platform != 'darwin'"]` and `dev = ["pytest>=8"]`.
    - `[tool.pytest.ini_options] testpaths = ["tests"]`, `pythonpath = ["."]`.
  - `.gitignore`: standard Python ignores plus `.venv/`, `.env`, `eval/`.

  Run:
  ```powershell
  py -3.12 -m venv .venv
  .venv\Scripts\python -m pip install -e ".[dev]"
  ```
  Expected: `Successfully installed ... receipt-extractor-0.1.0`.

- [ ] **Step 2: Write the failing tests in `tests/test_schema.py`.**

```python
def test_money_accepts_strings_numbers_and_symbols():
    assert Item(total="$1,234.5").total == Decimal("1234.50")
    assert Item(total=3).total == Decimal("3.00")


def test_money_from_float_is_exact():
    assert Item(total=0.1 + 0.2).total == Decimal("0.30")


def test_money_trailing_minus_and_parentheses_are_negative():
    assert Item(total="0.50-").total == Decimal("-0.50")
    assert Item(total="(0.50)").total == Decimal("-0.50")


def test_blank_strings_become_null():
    item = Item(description="", total="  ")
    assert item.description is None and item.total is None


def test_money_serializes_as_two_decimal_string():
    assert Receipt(total="53.9").model_dump(mode="json")["total"] == "53.90"


def test_quantity_serializes_as_number():
    dumped = Receipt(items=[{"quantity": "1"}, {"quantity": "1.25"}]).model_dump(mode="json")
    assert [i["quantity"] for i in dumped["items"]] == [1, 1.25]


def test_card_last4_keeps_only_last_four_digits():
    assert Payment(card_last4="************4821").card_last4 == "4821"
    assert Payment(card_last4=4821).card_last4 == "4821"
    assert Payment(card_last4="21").card_last4 is None


def test_category_normalizes_case_spacing_and_unknowns():
    assert Item(category="Dairy").category is Category.DAIRY
    assert Item(category="Meat & Seafood").category is Category.MEAT_SEAFOOD
    assert Item(category="personal care").category is Category.PERSONAL_CARE
    assert Item(category="fruit").category is Category.OTHER


def test_purchased_at_normalizes_iso_local():
    assert Receipt(purchased_at="2026-12-13T14:32").purchased_at == "2026-12-13T14:32:00"
    assert Receipt(purchased_at="2026-12-13 14:32:05").purchased_at == "2026-12-13T14:32:05"
    assert Receipt(purchased_at="2026-12-13").purchased_at == "2026-12-13"


def test_purchased_at_rejects_timezones_and_other_formats():
    for bad in ("2026-12-13T14:32:00-05:00", "12/13/2026", "2026-13-45"):
        with pytest.raises(ValidationError):
            Receipt(purchased_at=bad)


def test_currency_uppercases_three_letter_codes():
    assert Receipt(currency="usd").currency == "USD"
    with pytest.raises(ValidationError):
        Receipt(currency="dollars")


def test_empty_receipt_has_defaults():
    r = Receipt()
    assert r.items == [] and r.warnings == [] and r.merchant == Merchant() and r.payment == Payment()
```

- [ ] **Step 3: Run the tests and confirm they fail.** Run: `.venv\Scripts\python -m pytest tests/test_schema.py -v`. Expected: an ImportError on `receipt_extractor.schema`.

- [ ] **Step 4: Implement `src/receipt_extractor/schema.py`.**
  - Normalize with `field_validator(..., mode="before")` so a normalizer can return `None`.
  - **Blank strings:** a blank or whitespace-only string becomes `None` for every optional field.
  - **Money** (`unit_price`, `total`, `subtotal`, `tax`):
    - Strip `$`, `,` and spaces.
    - A trailing `-` or wrapping parentheses means negative.
    - Floats go through `str()` first.
    - Then quantize to `Decimal("0.01")` with `ROUND_HALF_UP`.
    - Re-raise `decimal.InvalidOperation` as `ValueError`, so Pydantic reports a normal validation error.
  - **Quantity:** parsed like money but not quantized, since weights such as 1.234 lb are allowed. In JSON mode it serializes as an `int` when integral, otherwise as a `float` (`PlainSerializer(..., when_used="json")`).
  - **`card_last4`:** keep the digits only. With 4 or more digits, keep the last 4; otherwise `None`.
  - **Category:** lowercase and strip, replace `" & "`, `" and "`, spaces and `-` with `_`; an unknown value becomes `Category.OTHER`.
  - **`purchased_at`:** accept `YYYY-MM-DD`, or `YYYY-MM-DD[T or space]HH:MM[:SS]`, validated with `date.fromisoformat` or `datetime.fromisoformat`. Normalize the output to `YYYY-MM-DD` or `YYYY-MM-DDTHH:MM:SS`. Raise `ValueError` for a timezone offset or any other form.
  - **Currency:** uppercase; anything other than 3 letters raises `ValueError`.

- [ ] **Step 5: Run the tests and confirm they pass.** Run: `.venv\Scripts\python -m pytest tests/test_schema.py -v`. Expected: all pass.

- [ ] **Step 6: Commit.**
  ```powershell
  git add pyproject.toml .gitignore src tests
  git commit -m "Add project scaffold and receipt schema"
  ```

---

### Task 2: Math checks

**Files:**
- Create: `src/receipt_extractor/validation.py`, `tests/test_validation.py`

**Interfaces:**
- Consumes: `Receipt`, `Item` (Task 1).
- Produces: `check_math(receipt: Receipt) -> list[str]`.

- [ ] **Step 1: Write the failing tests in `tests/test_validation.py`.** A helper, `make(totals, subtotal, tax, total)`, builds a `Receipt` whose items have the given totals.

```python
def test_consistent_receipt_has_no_warnings():
    assert check_math(make(["3.49", "-0.50"], "2.99", "0.18", "3.17")) == []


def test_items_not_matching_subtotal():
    assert check_math(make(["51.60"], "52.10", "1.84", "53.94")) == [
        "Items add up to 51.60 but the receipt's subtotal is 52.10."
    ]


def test_one_cent_rounding_is_allowed():
    assert check_math(make(["2.98"], "2.99", "0.18", "3.17")) == []


def test_total_not_matching_subtotal_plus_tax():
    assert check_math(make(["2.99"], "2.99", "0.18", "3.27")) == [
        "Subtotal plus tax is 3.17 but the receipt's total is 3.27."
    ]


def test_missing_tax_counts_as_zero():
    assert check_math(make(["2.99"], "2.99", None, "2.99")) == []


def test_missing_subtotal_and_total_warn():
    w = check_math(make(["2.99"], None, None, None))
    assert w == ["Couldn't read the receipt's subtotal.", "Couldn't read the receipt's total."]


def test_unreadable_item_price_skips_item_check():
    assert check_math(make(["3.49", None], "9.99", "0.00", "9.99")) == [
        "Couldn't read the price of 1 item(s), so the items weren't checked against the subtotal."
    ]


def test_no_items_warns():
    assert check_math(make([], "2.99", "0.18", "3.17")) == ["Couldn't read any items."]
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run: `.venv\Scripts\python -m pytest tests/test_validation.py -v`. Expected: an ImportError.

- [ ] **Step 3: Implement `check_math`.**
  - A mismatch means `abs(diff) > Decimal("0.01")`. Format amounts with `f"{value:.2f}"`.
  - Warnings come in this order:
    1. No items, or some item prices unreadable.
    2. Items against the subtotal: only when every item total and the subtotal are known.
    3. Missing subtotal.
    4. Missing total.
    5. Subtotal plus tax against the total: only when both are known; a missing tax counts as 0.

- [ ] **Step 4: Run the tests and confirm they pass.** Run the same command. Expected: all pass.

- [ ] **Step 5: Commit.** Message: `Add receipt math checks`.

---

### Task 3: Prompt and model-output parsing

**Files:**
- Create: `src/receipt_extractor/prompt.py`, `src/receipt_extractor/parsing.py`, `tests/fakes.py`, `tests/test_parsing.py`

**Interfaces:**
- Consumes: `Receipt`, `Item`, `Merchant`, `Category` (Task 1).
- Produces:
  - `EXTRACTION_PROMPT: str`
  - `class ParseError(Exception)`
  - `parse_receipt(text: str) -> Receipt`. The returned warnings are parse warnings only.
  - `tests.fakes.SAMPLE_OUTPUT: str`, a consistent receipt whose JSON is as follows. Merchant "Fresh Mart"; `purchased_at` "2026-12-13T14:32:00"; currency "USD". Items: milk, quantity 1, 3.49, dairy; and "SAVINGS", total -0.50, discount. Subtotal 2.99, tax 0.18, total 3.17; card, last4 4821.

- [ ] **Step 1: Write the failing tests in `tests/test_parsing.py`.**

```python
def test_prompt_lists_every_category_and_key():
    for c in Category:
        assert c.value in EXTRACTION_PROMPT
    for key in ("merchant", "purchased_at", "currency", "items", "subtotal", "tax", "total", "card_last4", "null"):
        assert key in EXTRACTION_PROMPT


def test_parses_fenced_json():
    assert parse_receipt("```json\n" + SAMPLE_OUTPUT + "\n```").total == Decimal("3.17")


def test_parses_json_surrounded_by_prose():
    r = parse_receipt("Here is the receipt:\n" + SAMPLE_OUTPUT + "\nHope that helps!")
    assert r.payment.card_last4 == "4821" and r.warnings == []


def test_no_json_object_raises():
    for text in ("I can't read this receipt.", "[1, 2]", '{"total": '):
        with pytest.raises(ParseError):
            parse_receipt(text)


def test_unreadable_field_is_blanked_with_warning():
    data = json.loads(SAMPLE_OUTPUT) | {"total": "abc", "purchased_at": "12/13/2026"}
    r = parse_receipt(json.dumps(data))
    assert r.total is None and r.purchased_at is None
    assert "Couldn't read total; left blank." in r.warnings
    assert "Couldn't read purchased_at; left blank." in r.warnings


def test_bad_item_entry_and_wrong_shaped_object_are_blanked():
    data = json.loads(SAMPLE_OUTPUT) | {"merchant": "Fresh Mart"}
    data["items"] = ["oops"] + data["items"]
    r = parse_receipt(json.dumps(data))
    assert r.items[0] == Item() and r.merchant == Merchant()
    assert "Couldn't read items[0]; left blank." in r.warnings
    assert "Couldn't read merchant; left blank." in r.warnings


def test_model_supplied_warnings_are_ignored():
    data = json.loads(SAMPLE_OUTPUT) | {"warnings": ["trust me"]}
    assert "trust me" not in parse_receipt(json.dumps(data)).warnings
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run: `.venv\Scripts\python -m pytest tests/test_parsing.py -v`. Expected: an ImportError.

- [ ] **Step 3: Write `EXTRACTION_PROMPT` in `prompt.py`.** Build it from `Category` so the list can't drift. It instructs the model:
  - Reply with one JSON object only, in the exact key shape of `Receipt` minus `warnings`.
  - Use `null` for anything unreadable, and never guess.
  - Write money as strings like `"3.49"`; discounts, coupons and savings are items with a negative total and category `discount`.
  - Give `card_last4` as the last 4 digits only.
  - Give `purchased_at` as ISO local time.
  - Use categories from the list only.
  - Include every line item.

- [ ] **Step 4: Implement `parse_receipt` in `parsing.py`.**
  - Strip any code fences.
  - Find the first `{` and decode it with `json.JSONDecoder().raw_decode`. A missing or undecodable object, or a top-level value that isn't a dict, raises `ParseError`.
  - Drop a `warnings` key.
  - Then repeat at most 20 rounds: `Receipt.model_validate(data)`. On `ValidationError`, for each error `loc`:
    - Walk `data` to the parent. If the leaf is a `str` key, pop it; if it is an `int` index, replace that element with `{}`.
    - If the walk fails, pop the top-level key `loc[0]`.
    - Record `"Couldn't read {path}; left blank."`, where `path` renders a loc such as `("items", 0, "total")` as `items[0].total`.
  - Return the receipt with the recorded warnings.

- [ ] **Step 5: Run the tests and confirm they pass.** Run the same command. Expected: all pass.

- [ ] **Step 6: Commit.** Message: `Add extraction prompt and model-output parsing`.

---

### Task 4: Image loading

**Files:**
- Create: `src/receipt_extractor/images.py`, `tests/test_images.py`
- Modify: `tests/fakes.py` (add `image_bytes`)

**Interfaces:**
- Produces:
  - `class UnsupportedImageType(Exception)`, mapped to 415.
  - `class UnreadableImage(Exception)`, mapped to 422.
  - `MAX_PIXELS = 8_000_000`
  - `load_image(data: bytes, content_type: str | None = None) -> PIL.Image.Image`, which returns an RGB image with EXIF orientation applied.
  - `tests.fakes.image_bytes(fmt: str = "PNG", size: tuple[int, int] = (50, 50), **save_kwargs) -> bytes`

- [ ] **Step 1: Write the failing tests in `tests/test_images.py`.**

```python
def test_png_and_jpeg_load_as_rgb():
    for fmt in ("PNG", "JPEG", "WEBP"):
        assert load_image(image_bytes(fmt)).mode == "RGB"


def test_exif_rotation_is_applied():
    exif = Image.Exif()
    exif[0x0112] = 6
    assert load_image(image_bytes("JPEG", (400, 200), exif=exif)).size == (200, 400)


def test_heic_loads():
    try:
        data = image_bytes("HEIF")
    except Exception:
        pytest.skip("HEIF encoder not available in this environment")
    assert load_image(data, "image/heic").mode == "RGB"


def test_octet_stream_content_type_is_accepted():
    assert load_image(image_bytes("PNG"), "application/octet-stream").size == (50, 50)


def test_unsupported_content_type_rejected():
    with pytest.raises(UnsupportedImageType):
        load_image(image_bytes("PNG"), "application/pdf")


def test_unsupported_format_rejected():
    with pytest.raises(UnsupportedImageType):
        load_image(image_bytes("GIF"))


def test_garbage_bytes_unreadable():
    with pytest.raises(UnreadableImage):
        load_image(b"not an image", "image/jpeg")


def test_tall_receipt_keeps_full_resolution():
    assert load_image(image_bytes("PNG", (1000, 6000))).size == (1000, 6000)


def test_huge_photo_downscaled_to_pixel_cap():
    w, h = load_image(image_bytes("PNG", (4000, 4000))).size
    assert w == h and w * h <= MAX_PIXELS
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run: `.venv\Scripts\python -m pytest tests/test_images.py -v`. Expected: an ImportError.

- [ ] **Step 3: Implement `load_image`.**
  - Call `pillow_heif.register_heif_opener()` at import time.
  - Allowed content types: `image/jpeg`, `image/png`, `image/webp`, `image/heic`, `image/heif`, `application/octet-stream`, or `None`. Anything else raises `UnsupportedImageType`.
  - Decode with `Image.open(...)` and `.load()`. Any decode failure, including `Image.DecompressionBombError`, raises `UnreadableImage`.
  - If `img.format` is not one of `{"JPEG", "PNG", "WEBP", "HEIF"}`, raise `UnsupportedImageType`.
  - Then apply `ImageOps.exif_transpose`, convert to `"RGB"`, and above `MAX_PIXELS` resize by `sqrt(MAX_PIXELS / (w*h))` with LANCZOS.

- [ ] **Step 4: Run the tests and confirm they pass.** Run the same command. Expected: all pass, with `test_heic_loads` possibly skipped.

- [ ] **Step 5: Commit.** Message: `Add image loading for phone photos`.

---

### Task 5: Backend interface and extractor

**Files:**
- Create: `src/receipt_extractor/backends/__init__.py` (empty for now), `src/receipt_extractor/backends/base.py`, `src/receipt_extractor/extractor.py`, `tests/test_extractor.py`
- Modify: `tests/fakes.py` (add `FakeBackend`)

**Interfaces:**
- Consumes: `EXTRACTION_PROMPT` and `parse_receipt`/`ParseError` (Task 3); `check_math` (Task 2).
- Produces:
  - `class BackendUnavailable(Exception)`
  - `class Backend(Protocol)`, with attributes `name: str`, `model: str`, `device: str`, and methods `load() -> None` and `generate(image: Image.Image, prompt: str) -> str`.
  - `class ExtractionError(Exception)`
  - `Extractor(backend: Backend, max_attempts: int = 2)`, with `.extract(image) -> Receipt`.
  - `tests.fakes.FakeBackend(outputs: list[str] | None = None, *, delay=0.0, load_delay=0.0, load_error=None, generate_error=None)`:
    - Attributes: `name="fake"`, `model="fake-model"`, `device="cpu"`, plus counters `calls` and `max_concurrent`.
    - `outputs` defaults to `[SAMPLE_OUTPUT]`, and the last output repeats.

- [ ] **Step 1: Write the failing tests in `tests/test_extractor.py`.**

```python
def test_returns_receipt_with_math_warnings():
    bad_total = json.dumps(json.loads(SAMPLE_OUTPUT) | {"total": "9.99"})
    r = Extractor(FakeBackend([bad_total])).extract(IMG)
    assert r.warnings == ["Subtotal plus tax is 3.17 but the receipt's total is 9.99."]


def test_retries_once_after_unparseable_output():
    backend = FakeBackend(["sorry, can't help", SAMPLE_OUTPUT])
    assert Extractor(backend).extract(IMG).total == Decimal("3.17") and backend.calls == 2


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
```

  (`IMG = Image.new("RGB", (10, 10))`.)

- [ ] **Step 2: Run the tests and confirm they fail.** Run: `.venv\Scripts\python -m pytest tests/test_extractor.py -v`. Expected: an ImportError.

- [ ] **Step 3: Implement `base.py`, `extractor.py` and `FakeBackend`.**
  - `Extractor` holds a `threading.Lock` around `backend.generate`.
  - On `ParseError` it retries up to `max_attempts` in total, then raises `ExtractionError("The model didn't return receipt data.")`.
  - The final warnings are the parse warnings followed by `check_math(receipt)`.

- [ ] **Step 4: Run the tests and confirm they pass.** Run the same command. Expected: all pass.

- [ ] **Step 5: Commit.** Message: `Add backend interface and extractor`.

---

### Task 6: Settings and HTTP API

**Files:**
- Create: `src/receipt_extractor/config.py`, `src/receipt_extractor/api.py`, `.env.example`, `tests/test_config.py`, `tests/test_api.py`

**Interfaces:**
- Consumes: `Extractor`, `ExtractionError`, `Backend`, `BackendUnavailable` (Task 5); `load_image` and its errors (Task 4); `Receipt` (Task 1).
- Produces:
  - `Settings(BaseSettings)`:
    - Fields and defaults: `backend: Literal["local","remote"]="local"`; `model_id="meta-llama/Llama-3.2-11B-Vision-Instruct"`; `device: Literal["auto","cuda","cpu","mps"]="auto"`; `quantization: Literal["4bit","8bit","none"] | None = None`; `hf_token: SecretStr | None = None`; `max_new_tokens=1536`; `remote_base_url: str|None=None`; `remote_model: str|None=None`; `remote_api_key: SecretStr|None=None`; `max_upload_mb=15`; `extract_timeout_s=180.0`; `host="127.0.0.1"`; `port=8000`.
    - Config: `env_file=".env"`, `extra="ignore"`, `protected_namespaces=()`.
  - `create_app(settings: Settings, backend: Backend, *, load_in_background: bool = True) -> FastAPI`

- [ ] **Step 1: Write the failing tests in `tests/test_config.py`.** Build settings with `Settings(_env_file=None, ...)` so a developer's own `.env` never leaks in.

```python
def test_defaults(
    monkeypatch,
): ...  # first monkeypatch.delenv(name, raising=False) for every Global Constraints variable, then assert every default listed in Interfaces


def test_reads_spec_env_var_names(monkeypatch):
    env = {
        "BACKEND": "remote",
        "REMOTE_BASE_URL": "http://s/v1",
        "REMOTE_MODEL": "m",
        "REMOTE_API_KEY": "k",
        "MODEL_ID": "x/y",
        "DEVICE": "cpu",
        "QUANTIZATION": "none",
        "HF_TOKEN": "t",
        "MAX_UPLOAD_MB": "5",
        "EXTRACT_TIMEOUT_S": "30",
        "HOST": "0.0.0.0",
        "PORT": "9000",
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    s = Settings(_env_file=None)
    assert (s.backend, s.remote_model, s.remote_api_key.get_secret_value(), s.device, s.port) == (
        "remote",
        "m",
        "k",
        "cpu",
        9000,
    )


def test_remote_requires_url_and_model(monkeypatch):
    monkeypatch.setenv("BACKEND", "remote")
    with pytest.raises(ValidationError, match="REMOTE_BASE_URL"):
        Settings(_env_file=None)
```

- [ ] **Step 2: Write the failing tests in `tests/test_api.py`.** Each test uses `with TestClient(create_app(settings, backend, load_in_background=False)) as client`, except the loading test, which uses `True`. The required responses:

  | Test | Setup | Expect |
  |---|---|---|
  | `test_health_reports_backend` | `FakeBackend()` | 200, `{"status":"ready","backend":"fake","model":"fake-model","device":"cpu","error":None}` |
  | `test_extract_returns_receipt_json` | upload PNG | 200; `total=="3.17"`, `payment.card_last4=="4821"`, `items[0].quantity==1`, `warnings==[]` |
  | `test_too_large_is_413` | `max_upload_mb=1`, 1 MiB + 1 byte | 413, `"File is larger than 1 MB."` |
  | `test_empty_upload_is_422` | 0 bytes | 422, `"The upload was empty."` |
  | `test_unsupported_type_is_415` | GIF | 415, `"Unsupported file type. Send a JPEG, PNG, WebP or HEIC photo."` |
  | `test_undecodable_is_422` | `b"junk"` as `image/jpeg` | 422, `"Couldn't open that image."` |
  | `test_still_loading_is_503` | `FakeBackend(load_delay=5)`, background load | health `status=="loading"`; extract 503, `"The model is still loading. Try again in a minute."` |
  | `test_failed_load_is_503_and_health_shows_error` | `load_error=RuntimeError("no GPU")` | health `status=="error"`, `error=="no GPU"`; extract 503, `"The model failed to load: no GPU"` |
  | `test_timeout_is_504` | `extract_timeout_s=0.1`, `FakeBackend(delay=1)` | 504, `"Reading the receipt took longer than 0.1 seconds."` (the seconds are formatted with `:g`) |
  | `test_backend_unavailable_is_503` | `generate_error=BackendUnavailable("Couldn't reach the model server at http://x.")` | 503, the same text |
  | `test_unreadable_model_output_is_422` | `FakeBackend(["nope"])` | 422, `"Couldn't read a receipt from this image. Try a clearer photo."` |

- [ ] **Step 3: Run the tests and confirm they fail.** Run: `.venv\Scripts\python -m pytest tests/test_config.py tests/test_api.py -v`. Expected: ImportErrors.

- [ ] **Step 4: Implement `config.py`.** A `model_validator` raises `"BACKEND=remote needs REMOTE_BASE_URL and REMOTE_MODEL."` when either is missing.

- [ ] **Step 5: Implement `api.py`.**
  - **Lifespan:** runs `backend.load()` in a daemon thread (or inline), setting `app.state.status` to `loading`, then `ready` or `error`, and `app.state.load_error` to `str(exc)`.
  - **`GET /health`:** returns the status, `backend.name`, `backend.model`, `backend.device` and the error.
  - **`POST /receipts/extract`** (`file: UploadFile`, `response_model=Receipt`) runs in this order:
    1. Read up to the limit plus 1 byte, giving 413.
    2. An empty file gives 422.
    3. `load_image` gives 415 or 422.
    4. A status other than ready gives 503.
    5. `await asyncio.wait_for(asyncio.to_thread(extractor.extract, img), settings.extract_timeout_s)`, where a timeout gives 504, `BackendUnavailable` gives 503 with its message, and `ExtractionError` gives 422.

- [ ] **Step 6: Write `.env.example`.** List every variable from Global Constraints with its default and a one-line comment. `HF_TOKEN` is left blank.

- [ ] **Step 7: Run the tests and confirm they pass.** Run: `.venv\Scripts\python -m pytest -v`. Expected: the whole suite passes.

- [ ] **Step 8: Commit.** Message: `Add settings and HTTP API`.

---

### Task 7: Remote backend (OpenAI-compatible server)

**Files:**
- Create: `src/receipt_extractor/backends/remote.py`, `tests/test_remote.py`

**Interfaces:**
- Consumes: `BackendUnavailable` (Task 5).
- Produces: `RemoteBackend(base_url: str, model: str, api_key: str | None = None, *, max_tokens: int = 1536, timeout: float = 180.0, transport: httpx.BaseTransport | None = None)`.
  - `name="remote"`, `device="remote"`, `model=model`.
  - `load()` builds the `httpx.Client` and makes no network call.

- [ ] **Step 1: Write the failing tests in `tests/test_remote.py`.** All of them use `httpx.MockTransport`, with `base_url="http://server/v1/"`.

```python
def test_sends_openai_compatible_request():
    # capture the request; assert:
    assert req.url == "http://server/v1/chat/completions"
    assert body["model"] == "vision-model" and body["temperature"] == 0 and body["max_tokens"] == 1536
    text_part, image_part = body["messages"][0]["content"]
    assert text_part == {"type": "text", "text": "PROMPT"}
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert req.headers["Authorization"] == "Bearer k"


def test_no_auth_header_without_key(): ...  # "Authorization" not in req.headers
def test_returns_message_text(): ...  # {"choices":[{"message":{"content":"{}"}}]} -> "{}"
def test_connection_error_is_unavailable(): ...  # ConnectError -> "Couldn't reach the model server at http://server/v1."
def test_rejected_key_is_unavailable(): ...  # 401 -> "The model server rejected the API key (HTTP 401)."
def test_server_error_is_unavailable(): ...  # 500 -> "The model server returned HTTP 500."
def test_reply_without_text_is_unavailable(): ...  # {} -> "The model server's reply had no text."
```

  Each `...` test asserts `BackendUnavailable` with exactly that message, except `test_returns_message_text`, which asserts the returned string.

- [ ] **Step 2: Run the tests and confirm they fail.** Run: `.venv\Scripts\python -m pytest tests/test_remote.py -v`. Expected: an ImportError.

- [ ] **Step 3: Implement `RemoteBackend`.**
  - Encode the image as JPEG at quality 90 and send it as a base64 data URL.
  - 401 and 403 share the rejected-key message.
  - Any `httpx.HTTPError` raised while sending gives the "Couldn't reach" message, using `base_url.rstrip("/")`.

- [ ] **Step 4: Run the tests and confirm they pass.** Run the same command. Expected: all pass.

- [ ] **Step 5: Commit.** Message: `Add remote OpenAI-compatible backend`.

---

### Task 8: Local backend (your own GPU or CPU)

**Files:**
- Create: `src/receipt_extractor/backends/hardware.py`, `src/receipt_extractor/backends/local.py`, `scripts/make_sample_receipt.py`, `tests/fixtures/sample_receipt.png`, `tests/test_hardware.py`, `tests/test_local.py`

**Interfaces:**
- Consumes: `BackendUnavailable` (Task 5).
- Produces:
  - `class ConfigError(Exception)` in `hardware.py`.
  - `resolve_device(requested: str, cuda_available: bool, mps_available: bool) -> str`
  - `resolve_quantization(requested: str | None, device: str) -> str`
  - `LocalBackend(model_id: str, device: str = "auto", quantization: str | None = None, hf_token: str | None = None, max_new_tokens: int = 1536)`:
    - `name="local"`, `model=model_id`. `device` holds the requested value until `load()` replaces it with the resolved one.
    - Methods `load()`, `generate()`, and `unload()`, where `unload()` frees GPU memory.

- [ ] **Step 1: Owner prerequisite (the user does this, not the agent).**
  - Accept Meta's license at https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct.
  - Then run `hf auth login`, or put `HF_TOKEN=...` in `.env`.
  - The agent pauses here and asks the owner if this isn't done yet.

- [ ] **Step 2: Install the ML extra with CUDA PyTorch.**
  ```powershell
  .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
  .venv\Scripts\python -m pip install -e ".[local,dev]"
  .venv\Scripts\python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
  ```
  Expected: `True NVIDIA GeForce RTX 4070`. If pytorch.org lists a newer CUDA index, use that one.

- [ ] **Step 3: Write the failing tests.**

```python
# tests/test_hardware.py
def test_auto_prefers_cuda_then_mps_then_cpu():
    assert resolve_device("auto", True, True) == "cuda"
    assert resolve_device("auto", False, True) == "mps"
    assert resolve_device("auto", False, False) == "cpu"


def test_explicit_cuda_without_gpu_errors():
    with pytest.raises(ConfigError, match="DEVICE=cuda but no NVIDIA GPU is visible to PyTorch."):
        resolve_device("cuda", False, False)


def test_quantization_defaults():
    assert resolve_quantization(None, "cuda") == "4bit"
    assert resolve_quantization(None, "cpu") == "none" and resolve_quantization(None, "mps") == "none"


def test_bitsandbytes_needs_cuda():
    with pytest.raises(
        ConfigError, match=r"QUANTIZATION=4bit needs DEVICE=cuda \(bitsandbytes only runs on NVIDIA GPUs\)\."
    ):
        resolve_quantization("4bit", "cpu")


# tests/test_local.py  (pytest.importorskip("transformers"))
def test_gated_model_error_explains_license(monkeypatch):
    # make transformers.AutoProcessor.from_pretrained raise huggingface_hub.errors.GatedRepoError
    with pytest.raises(ConfigError) as e:
        LocalBackend("meta-llama/X", device="cpu").load()
    assert "huggingface.co/meta-llama/X" in str(e.value) and "HF_TOKEN" in str(e.value)
```

- [ ] **Step 4: Run the tests and confirm they fail.** Run: `.venv\Scripts\python -m pytest tests/test_hardware.py tests/test_local.py -v`. Expected: ImportErrors.

- [ ] **Step 5: Implement `hardware.py` and `local.py`.**
  - **`load()`:**
    - Import torch and transformers inside the function, then resolve the device and quantization.
    - dtype: `bfloat16` on cuda and cpu, `float16` on mps.
    - 4bit: `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)`. 8bit: `load_in_8bit=True`.
    - Load with `AutoProcessor` and `AutoModelForImageTextToText.from_pretrained(model_id, token=..., device_map=device, ...)`.
    - Map `GatedRepoError`/`RepositoryNotFoundError` to `ConfigError("No access to {model_id}. Accept the license at https://huggingface.co/{model_id} and set HF_TOKEN (or run `hf auth login`).")`.
  - **`generate()`:**
    - Build messages `[{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]`.
    - Call `processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(model.device, dtype=<dtype>)`.
    - Under `torch.inference_mode()`, call `model.generate(**inputs, max_new_tokens=..., do_sample=False)`.
    - Decode only the new tokens, with `skip_special_tokens=True`.

- [ ] **Step 6: Run the tests and confirm they pass.** Run the same command. Expected: all pass.

- [ ] **Step 7: Make the sample receipt fixture.**
  - `scripts/make_sample_receipt.py` renders a 600-px-wide white receipt with Pillow's default font at size 28, black text, one line each:
    - `FRESH MART`
    - `123 Main St, Columbus, OH`
    - `12/13/2026  14:32`
    - `WHOLE MILK 1GAL  3.49`
    - `BANANAS  1.27`
    - `WHEAT BREAD  2.99`
    - `SAVINGS  -0.50`
    - `SUBTOTAL  7.25`
    - `TAX  0.44`
    - `TOTAL  7.69`
    - `VISA ************4821`
  - Prices are right-aligned. It writes `tests/fixtures/sample_receipt.png`.
  - Run: `.venv\Scripts\python scripts/make_sample_receipt.py`. Expected: the PNG exists, and opening it shows the lines above.

- [ ] **Step 8: GPU smoke test.** Run the following (the first run downloads about 21 GB):
  ```powershell
  .venv\Scripts\python -c "from PIL import Image; from receipt_extractor.backends.local import LocalBackend; from receipt_extractor.prompt import EXTRACTION_PROMPT; b = LocalBackend('meta-llama/Llama-3.2-11B-Vision-Instruct'); b.load(); print(b.device); print(b.generate(Image.open('tests/fixtures/sample_receipt.png').convert('RGB'), EXTRACTION_PROMPT))"
  ```
  Expected: `cuda`, then JSON text containing `7.69` and `4821`.

- [ ] **Step 9: Commit.** Message: `Add local Hugging Face backend for GPU or CPU`.

---

### Task 9: Wiring, CLI and README

**Files:**
- Modify: `src/receipt_extractor/backends/__init__.py`
- Create: `src/receipt_extractor/__main__.py`, `README.md`, `tests/test_cli.py`

**Interfaces:**
- Consumes: `Settings`, `create_app` (Task 6); `RemoteBackend` (Task 7); `LocalBackend` (Task 8); `load_image` (Task 4); `Extractor` (Task 5).
- Produces:
  - `create_backend(settings: Settings) -> Backend`, in `backends/__init__.py`.
  - `main(argv: list[str] | None = None) -> int`, in `__main__.py`. It covers `python -m receipt_extractor [serve]` and `python -m receipt_extractor extract PHOTO`.

- [ ] **Step 1: Write the failing tests in `tests/test_cli.py`.**

```python
def test_create_backend_remote():
    b = create_backend(
        Settings(_env_file=None, backend="remote", remote_base_url="http://s/v1", remote_model="m", remote_api_key="k")
    )
    assert isinstance(b, RemoteBackend) and b.model == "m"


def test_create_backend_local_defaults():
    b = create_backend(Settings(_env_file=None))
    assert isinstance(b, LocalBackend) and b.model == "meta-llama/Llama-3.2-11B-Vision-Instruct"


def test_cli_extract_prints_json(monkeypatch, capsys, tmp_path):
    photo = tmp_path / "r.png"
    photo.write_bytes(image_bytes("PNG"))
    monkeypatch.setattr("receipt_extractor.__main__.create_backend", lambda s: FakeBackend())
    assert main(["extract", str(photo)]) == 0
    assert json.loads(capsys.readouterr().out)["total"] == "3.17"


def test_cli_extract_missing_file(capsys):
    assert main(["extract", "nope.png"]) == 1 and "nope.png" in capsys.readouterr().err
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run: `.venv\Scripts\python -m pytest tests/test_cli.py -v`. Expected: an ImportError.

- [ ] **Step 3: Implement `create_backend` and `main`.**
  - `create_backend` imports `LocalBackend` inside the function and passes the secret values with `.get_secret_value()`.
    - Remote: `RemoteBackend(remote_base_url, remote_model, api_key, max_tokens=max_new_tokens, timeout=extract_timeout_s)`.
    - Local: `LocalBackend(model_id, device, quantization, hf_token, max_new_tokens)`.
  - `main` uses argparse:
    - `serve` (the default) runs `uvicorn.run(create_app(s, create_backend(s)), host=s.host, port=s.port)`.
    - `extract` loads the backend synchronously, runs `Extractor`, and prints `receipt.model_dump_json(indent=2)`.
    - Errors go to stderr with exit code 1.

- [ ] **Step 4: Run the tests and confirm they pass.** Run: `.venv\Scripts\python -m pytest -v`. Expected: the whole suite passes.

- [ ] **Step 5: End-to-end check on the GPU.**
  - Run `.venv\Scripts\python -m receipt_extractor extract tests\fixtures\sample_receipt.png`. Expected: JSON with `"total": "7.69"`, `"card_last4": "4821"`, and `"warnings": []`.
  - Then run `.venv\Scripts\python -m receipt_extractor`, open http://127.0.0.1:8000/health, and wait until it shows `"status": "ready"` and `"device": "cuda"`.
  - Upload the fixture at http://127.0.0.1:8000/docs. Expected: the same JSON.

- [ ] **Step 6: CPU check.**
  - Run with `$env:DEVICE="cpu"; $env:MODEL_ID="ibm-granite/granite-vision-3.3-2b"; .venv\Scripts\python -m receipt_extractor extract tests\fixtures\sample_receipt.png`. Expected: JSON within a few minutes.
  - If it fails to load or returns no JSON, try `google/gemma-3-4b-it` (gated: needs Google's license accepted).
  - Record whichever works for the README.

- [ ] **Step 7: Write `README.md`.** Sections, in order:
  1. What it does: an example request and response.
  2. Requirements.
  3. Install: Windows and Linux/macOS, including the CUDA PyTorch line.
  4. Hugging Face access: license plus `hf auth login` or `HF_TOKEN`.
  5. Choosing your compute:
     - GPU (the default).
     - CPU, with the small model confirmed in Step 6.
     - Your own model server, with an Ollama example: `ollama pull llama3.2-vision`, `BACKEND=remote`, `REMOTE_BASE_URL=http://localhost:11434/v1`, `REMOTE_MODEL=llama3.2-vision`.
  6. Running: serve, `/docs`, and `extract`.
  7. Scanning from your phone: `HOST=0.0.0.0` on a trusted home network only, because there is no login yet.
  8. Response fields and warnings.

- [ ] **Step 8: Commit.** Message: `Add CLI, backend selection and README`.

---

### Task 10: Model comparison on your own receipts

**Files:**
- Create: `src/receipt_extractor/evaluation.py`, `scripts/eval_models.py`, `tests/test_evaluation.py`
- Modify: `README.md` (add an "Comparing models" section)

**Interfaces:**
- Consumes: `Receipt` (Task 1), `LocalBackend` including `unload()` (Task 8), `Extractor` (Task 5), `load_image` (Task 4).
- Produces: `score_receipt(expected: Receipt, actual: Receipt) -> dict[str, float]`, with keys drawn from `merchant`, `date`, `subtotal`, `tax`, `total`, `card` and `items`.

- [ ] **Step 1: Write the failing tests in `tests/test_evaluation.py`.**

```python
def test_perfect_match_scores_one():
    r = parse_receipt(SAMPLE_OUTPUT)
    assert set(score_receipt(r, r).values()) == {1.0}


def test_fields_are_compared_sensibly():
    exp = parse_receipt(SAMPLE_OUTPUT)
    act = exp.model_copy(
        update={"total": Decimal("3.18"), "purchased_at": "2026-12-13", "merchant": Merchant(name=" fresh  MART ")}
    )
    s = score_receipt(exp, act)
    assert s["total"] == 0.0 and s["date"] == 1.0 and s["merchant"] == 1.0


def test_fields_missing_from_expected_are_not_scored():
    exp = parse_receipt(SAMPLE_OUTPUT).model_copy(update={"tax": None})
    assert "tax" not in score_receipt(exp, exp)


def test_items_scored_as_multiset_of_totals():
    exp = Receipt(items=[{"total": "3.49"}, {"total": "3.49"}, {"total": "1.00"}])
    act = Receipt(items=[{"total": "3.49"}, {"total": "1.00"}, {"total": "2.00"}])
    assert score_receipt(exp, act)["items"] == pytest.approx(2 / 3)
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run: `.venv\Scripts\python -m pytest tests/test_evaluation.py -v`. Expected: an ImportError.

- [ ] **Step 3: Implement `score_receipt`.**
  - Merchant names are compared case-insensitively with whitespace collapsed. `date` compares the first 10 characters of `purchased_at`.
  - Money and card values are compared exactly.
  - `items` is the multiset overlap of item totals divided by the expected count.
  - A field whose expected value is `None` is left out, and `items` is left out when the expected receipt has none.

- [ ] **Step 4: Run the tests and confirm they pass.** Run the same command. Expected: all pass.

- [ ] **Step 5: Implement `scripts/eval_models.py`.**
  - Usage: `--data eval/receipts`, `--models` (default: the two model IDs from Global Constraints), and `--write-drafts`.
  - For each model, load a `LocalBackend` and go through each `*.jpg/*.jpeg/*.png/*.webp/*.heic` in the data folder:
    - Time the extraction.
    - If `<stem>.json` exists, score against it; otherwise, with `--write-drafts`, write `<stem>.draft.json`.
  - Call `unload()` before the next model.
  - Print one row per model: receipts scored, mean seconds per receipt, and a percentage for each score key.

- [ ] **Step 6: Owner step.**
  - The owner puts 5–10 real receipt photos in `eval/receipts/`, which is gitignored.
  - Run: `.venv\Scripts\python scripts/eval_models.py --data eval/receipts --write-drafts`.
  - The owner then corrects each `*.draft.json` and renames it to `<stem>.json`.
  - Gemma 3 12B is gated: accept Google's license at https://huggingface.co/google/gemma-3-12b-it first.

- [ ] **Step 7: Run the comparison and record the result.**
  - Run: `.venv\Scripts\python scripts/eval_models.py --data eval/receipts`. Expected: a two-row table.
  - The owner picks the default. If it's Gemma 3 12B, change the default `model_id` in `config.py`, `.env.example`, `README.md`, and `test_defaults`/`test_create_backend_local_defaults`.

- [ ] **Step 8: Commit.** Message: `Add model comparison on your own receipts`.
