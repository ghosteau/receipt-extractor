# Receipt Extractor: Design

Date: 2026-12-13
Status: draft, awaiting owner approval

## Intent

Send a photo of a receipt, get structured JSON back: store, date, line items,
totals, and how it was paid. It starts as a personal project for the owner's
own grocery receipts, with a phone as the camera.

It is the foundation for later work, none of which is in v1: saving receipts,
matching receipts to bank transactions, and AI analysis of spending habits.

Anyone who runs it uses their own compute: their GPU, their CPU, or a model
server they run. The owner's GPU only ever serves the owner.

## Goals (v1)

- An HTTP API with one extraction endpoint: photo in, receipt JSON out.
- Runs on open-weights models from American or Western labs, downloaded from
  Hugging Face (Meta, Google, Microsoft, IBM and similar).
- The person running it chooses the compute, through configuration: local GPU,
  local CPU, or a remote model server of their own.
- A browser page for trying it out without any app (FastAPI's `/docs`).
- The JSON captures, from day one, the fields that later bank matching needs:
  date and time, total, and the card's last 4 digits.

## Non-goals (v1)

- Saving receipts or any database. (This is the natural next step once
  extraction is reliable.)
- Accounts, logins, or a shared hosted service.
- Bank linking or spending analysis.
- A mobile app.
- Hosted commercial model APIs (OpenAI, Anthropic). The backend design leaves
  room to add one later as a new backend.

## Anti-goals

- Guessing. A made-up total is worse than a blank one: anything the model
  can't read comes back as `null`.
- Silent bad math. If the numbers on the receipt don't add up, the response
  says so.
- Using models from Chinese labs, whether as defaults or as recommended options
  (owner's requirement).
- Storing or returning full card numbers. Only the last 4 digits are ever kept.

## Constraints

- Owner's machine: Windows 11, NVIDIA RTX 4070 (12 GB), Ryzen 7 7700, 32 GB
  RAM, Python 3.12 and 3.14 installed.
- Others may run it on Linux or macOS, with or without a GPU.
- Meta's Llama models are gated on Hugging Face. Each person who runs it accepts
  Meta's license on the model page and supplies their own Hugging Face token
  (`HF_TOKEN`). The software never ships a token.

## Approaches considered

1. **Model on the runner's own hardware (picked).** Free per receipt, and
   receipts never leave the runner's machine. The trade-offs: slower (probably
   10-30 s per receipt on a 4070), a little less accurate on long or faded
   receipts, and the machine must be on to scan from a phone. Picked because
   it is a Hugging Face model, it costs nothing, and it keeps financial data
   private.
2. **Hosted API (OpenAI or Anthropic).** The most accurate and fastest, and
   reachable from anywhere, at about a cent or less per receipt, but the
   receipt photos go to that company. Not in v1. The backend interface below
   lets it be added as one more backend.
3. **How the model is run: in-process vs. a separate model server.** Both are
   supported as backends (below). In-process Hugging Face `transformers` is the
   default: one process to start, and it really is an HF model. The remote
   backend covers people who already run a model server.

## Design

### Endpoints

- `POST /receipts/extract`: multipart upload, field `file`. Accepts JPEG,
  PNG, WebP and HEIC/HEIF (iPhone photos). Returns the receipt JSON below.
  Errors:
  - 415: unsupported file type.
  - 413: file too large.
  - 422: the image can't be decoded.
  - 503: the model is not loaded or the remote backend can't be reached.
  - 504: extraction timed out.
- `GET /health`: whether the model is ready, plus the active backend, model
  and device (for example `local / meta-llama/Llama-3.2-11B-Vision-Instruct /
  cuda`).
- `/docs`: FastAPI's built-in page; upload a photo and see the JSON.

### Receipt JSON

```json
{
  "merchant": {"name": "Kroger", "address": "123 Main St, Columbus, OH", "phone": null},
  "purchased_at": "2026-12-13T14:32:00",
  "currency": "USD",
  "items": [
    {"description": "GV WHOLE MILK 1GAL", "quantity": 1,
     "unit_price": "3.49", "total": "3.49", "category": "dairy"},
    {"description": "KROGER SAVINGS", "quantity": null,
     "unit_price": null, "total": "-0.50", "category": "discount"}
  ],
  "subtotal": "52.10",
  "tax": "1.84",
  "total": "53.94",
  "payment": {"method": "card", "card_last4": "4821"},
  "warnings": ["Items add up to 51.60 but the receipt's subtotal is 52.10."]
}
```

Rules:

- Money is a decimal string (`"3.49"`), parsed and checked with `Decimal`, and
  never handled as a float.
- Every field can be `null` when unreadable. The model is told not to guess.
- `purchased_at` is ISO 8601 local time with no time zone, since receipts
  don't print one. If only the date is readable, the time is `null` (exact
  representation is the builder's call).
- `card_last4` is exactly 4 digits or `null`. If the model returns anything
  longer, keep only the last 4 digits.
- Discounts, coupons and savings lines are items with negative totals, so the
  math checks still work.
- `category` comes from a fixed list so later spending analysis can group on
  it. Owner's call pending; proposed list: produce, dairy, meat_seafood,
  bakery, pantry, frozen, beverages, snacks, alcohol, household,
  personal_care, discount, other.
- `warnings` come from code, not the model. The service checks
  sum(item totals) against the subtotal, and subtotal + tax against the total,
  allowing 1 cent of rounding. Each mismatch becomes a plain-English warning.
  Missing totals also produce a warning.

### Compute backends

Chosen when the service starts, through environment variables or a `.env`
file, not per request:

- **`local`** (default): Hugging Face `transformers` in-process.
  - `MODEL_ID`, default `meta-llama/Llama-3.2-11B-Vision-Instruct`.
  - `DEVICE`: `auto` | `cuda` | `cpu` | `mps`. `auto` uses a GPU if one is
    present, otherwise the CPU.
  - `QUANTIZATION`: `4bit` | `8bit` | `none`. The default is `4bit` on CUDA
    (that is how the 11B model fits in 12 GB) and `none` elsewhere.
- **`remote`**: any OpenAI-compatible chat endpoint that accepts images. That
  covers the runner's own Ollama, llama.cpp server, vLLM or LM Studio, or a
  Hugging Face Inference Endpoint.
  - Settings: `REMOTE_BASE_URL`, `REMOTE_MODEL`, and optional
    `REMOTE_API_KEY`.

Both backends share the same prompt, JSON parsing and validation. A backend's
only job is to turn an image plus a prompt into text. Adding a backend later
(a hosted API, say) means one new class.

**CPU-only machines:** the 11B model on a CPU would take minutes per receipt.
The README recommends a small model for CPU, such as IBM Granite Vision 2B or
Google Gemma 3 4B. The builder confirms which small model actually works.

**Why the backend is set in configuration, not per request:** each person runs
their own copy of the service, pointed at their own hardware. Per-user linking
("connect my server to my account") only makes sense once there is a shared
hosted service with accounts, which comes later. Accepting a model server's
address in each request would also let any caller make the server contact
arbitrary addresses.

### Model choice

The default is Llama 3.2 11B Vision, in 4-bit on CUDA. Before settling on it,
an evaluation script runs 5-10 of the owner's real receipts, each with
hand-checked expected JSON, through both Llama 3.2 11B Vision and Gemma 3 12B.
It compares accuracy field by field, and time per receipt. The owner's receipt
photos and expected JSON live in a gitignored folder and never enter the repo.

### Testing

- Unit tests use a fake backend and need no GPU and no model download. They
  cover JSON parsing, money and date validation, the math warnings, the
  `card_last4` rule, file-type and size errors, and backend selection from
  configuration.
- Model quality is measured by the evaluation script, which is run by hand and
  is not part of the unit tests.

### Stack

Python 3.12: PyTorch and bitsandbytes wheels are the safest bet there, though
the builder may confirm 3.14 instead. The libraries are FastAPI, Pydantic
(including pydantic-settings for configuration), `transformers`, `torch`,
`bitsandbytes` (CUDA 4-bit), Pillow with `pillow-heif`, an HTTP client for the
remote backend, and pytest.

## Repository

- GitHub: `ghosteau/receipt-extractor` (private).
- Local folder: `C:\Users\cathe\Desktop\Programming\Projects\Python\receipt-extractor`.

## Left to the builder

- The exact prompt, and whether to retry once when the model returns invalid
  JSON.
- Image preprocessing: resizing, and EXIF rotation, since phone photos are
  often stored sideways.
- The upload size limit and the timeout values.
- Project layout and dependency tool (uv, or venv plus pip).
- How the model is loaded at startup: eagerly, or lazily on the first request,
  with `/health` reporting either way.

## Added 2026-12-26: cropping to the receipt

**Why.** Models see a fixed amount of detail. Gemma 4 couldn't read a 60-item receipt that filled a
third of a sideways photo, and read it almost perfectly once it was cropped and turned by hand. Long
grocery receipts are the main use.

**What.** `framing.py` finds the sheet of printed paper and crops to it. If the sheet is clearly wider
than tall it's sideways, since print runs across a receipt's narrow side; the model is then asked
which way up is right. It runs before every backend, and `AUTO_CROP=false` turns it off.

**Rule that settles every doubt.** Losing part of a receipt is worse than keeping some table, so when
unsure the whole photo is used. When a sideways receipt can't be turned with confidence, it's left
alone and the reply carries a warning.

**Approaches considered.**
- *Find the print* (rejected): it cut the prices off receipts with a wide gap before the price column.
- *Find the paper* (chosen): NumPy only, under 0.1 s, works the same for every model and computer.
- *Ask the model for the receipt's position* (rejected): slower, and differs from model to model.
- *Read the print's direction from the pixels* (rejected): wrong on dense receipts, where columns look like lines.

**Not included.** Flattening creases or tilt, and noticing upside-down receipts.

## Changed 2026-12-26: Gemma 4 12B is the default

**Why.** On 13 public receipt photos it got every store, date, tax and card number right, 92% of
totals and 98% of items. It's Apache-licensed and needs no Hugging Face account. Llama 3.2 11B Vision,
the default above, needs Meta's license and a login, and hasn't been run with this project.

**What.** `MODEL_ID` defaults to `google/gemma-4-12B-it`, and the comparison script writes its drafts
with it. Llama can still be chosen with `MODEL_ID`. This was decided on public photos, not the owner's, so
the comparison under "Model choice" is still worth running.
