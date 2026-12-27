# Receipt Extractor

Send a photo of a receipt, get structured JSON back: store, date, line items,
totals, and the last 4 digits of the card. The model runs on **your own
compute**: your NVIDIA GPU, your CPU, an Apple GPU, or a model server you
already run. Nothing is sent to a third-party AI service.

```powershell
curl.exe -F "file=@receipt.jpg" http://127.0.0.1:8000/receipts/extract
```

```json
{
  "merchant": {"name": "Fresh Mart", "address": "123 Main St, Columbus, OH", "phone": null},
  "purchased_at": "2026-12-13T14:32:00",
  "currency": "USD",
  "items": [
    {"description": "WHOLE MILK 1GAL", "quantity": 1, "unit_price": "3.49", "total": "3.49", "category": "dairy"},
    {"description": "SAVINGS", "quantity": null, "unit_price": null, "total": "-0.50", "category": "discount"}
  ],
  "subtotal": "2.99",
  "tax": "0.18",
  "total": "3.17",
  "payment": {"method": "card", "card_last4": "4821"},
  "warnings": []
}
```

## Requirements

- Python 3.12
- For the default model on a GPU: an NVIDIA GPU with at least 10 GB of memory
  (it was built on an RTX 4070, 12 GB) and about 25 GB of free disk for the download.
- Without a suitable GPU: use a small model on your CPU, or point it at a model
  server you run (see [Choosing your compute](#choosing-your-compute)).

## Install

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -e ".[local]"
```

Linux or macOS:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch torchvision   # Linux with NVIDIA: add --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -e ".[local]"
```

Using only your own model server (no local model)? Skip PyTorch and install
with `pip install -e .`.

Check that PyTorch sees your GPU (prints `True` on an NVIDIA machine):

```powershell
.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"
```

## The model

The default is Google's [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it). It's
Apache-licensed and needs no Hugging Face account. The first run downloads it (about 24 GB) into
your Hugging Face cache.

To use another vision model from Hugging Face, set `MODEL_ID`. Some, like Meta's Llama 3.2 11B
Vision (`meta-llama/Llama-3.2-11B-Vision-Instruct`), are gated:

1. Sign in at huggingface.co and accept the license on the
   [model page](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct).
2. Run `hf auth login` (or put `HF_TOKEN=...` in a `.env` file). Use your own
   token; never commit it.

If you live in the European Union, or your company is based there, Meta's license
[doesn't cover you](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct/blob/main/USE_POLICY.md)
for running that model.

## Choosing your compute

Copy `.env.example` to `.env` and change what you need. Every setting can also
be an environment variable.

**Your NVIDIA GPU (the default).** Nothing to set. The model loads compressed
to 4-bit, so it fits in 12 GB.

**Your CPU.** The default model would be far too slow on a CPU, so use IBM's small
Granite Vision model (also Apache-licensed, no account needed):

```ini
DEVICE=cpu
MODEL_ID=ibm-granite/granite-vision-3.3-2b
```

On an 8-core desktop CPU it reads a short receipt in about 2 minutes, and long ones take
several times that, so raise `EXTRACT_TIMEOUT_S`.

Check its results by hand. On 13 real receipts it got the total right on 69% and the date on
50%, and it often gives a card number that isn't on the receipt. Use a bigger model, on a GPU or a
server, for anything you rely on.

**An Apple GPU.** `DEVICE=auto` picks it up (`mps`). Use a small model as for CPU.

**A model server you run** (Ollama, llama.cpp, vLLM, LM Studio, or a Hugging
Face Inference Endpoint): anything with an OpenAI-compatible chat API that
accepts images. For example, with [Ollama](https://ollama.com):

```powershell
ollama pull llama3.2-vision
```

```ini
BACKEND=remote
REMOTE_BASE_URL=http://localhost:11434/v1
REMOTE_MODEL=llama3.2-vision
# REMOTE_API_KEY=only if your server needs one
```

Each person who runs this uses their own hardware. There's no shared server.

## Running

```powershell
.venv\Scripts\python -m receipt_extractor
```

- http://127.0.0.1:8000/docs is a page where you can upload a receipt and see the JSON.
- http://127.0.0.1:8000/health shows `loading` while the model loads (a minute
  or two for the large model), then `ready`, plus the backend, model and device.

To read one photo without starting the server:

```powershell
.venv\Scripts\python -m receipt_extractor extract path\to\receipt.jpg
```

### Calling it from code

It's an ordinary HTTP API: upload the photo as a form field named `file`.

```python
import httpx

with open("receipt.jpg", "rb") as photo:
    response = httpx.post(
        "http://127.0.0.1:8000/receipts/extract",
        files={"file": photo},
        timeout=310,  # a little longer than the server's own limit
    )

if response.is_success:
    receipt = response.json()
    print(receipt["merchant"]["name"], receipt["total"])
    for warning in receipt["warnings"]:
        print("Check:", warning)
else:
    print(response.json()["detail"])
```

Every field and error is described at `/docs`, and `/openapi.json` can generate a client for
most languages.

You can also skip the server and use it as a Python library:

```python
from pathlib import Path

from receipt_extractor.backends import create_backend
from receipt_extractor.config import Settings
from receipt_extractor.extractor import Extractor
from receipt_extractor.images import load_image

backend = create_backend(Settings())  # reads .env, like the server does
backend.load()
receipt = Extractor(backend).extract(load_image(Path("receipt.jpg").read_bytes()))
print(receipt.total, receipt.warnings)
```

### Scanning from your phone

By default the API only accepts connections from the same computer. To use it
from your phone on your home Wi-Fi, set `HOST=0.0.0.0`, then upload to
`http://<your-computer's-IP>:8000/docs` from the phone's browser. **There is no
login yet**, so only do this on a network you trust.

## What comes back

- Money is always a string with two decimals (`"3.49"`), never a rounded float.
- Anything the model couldn't read is `null`. It's told never to guess, but models do make
  mistakes, so treat the result as a draft and look at `warnings`.
- Discounts, coupons and savings are items with negative totals.
- `category` is one of: produce, dairy, meat_seafood, bakery, pantry, frozen,
  beverages, snacks, alcohol, household, personal_care, discount, other.
- `card_last4` holds only the last 4 digits; longer numbers are cut to 4.
- `warnings` lists anything worth checking, worked out by code rather than by
  the model. That covers items not adding up to the subtotal, subtotal plus
  tax not matching the total, missing totals, and fields that couldn't be read.

### Photos that read well

Before reading a photo, the app finds the receipt, crops to it, and turns it upright if it's lying
on its side. Models see a limited amount of detail, and this spends it on the print instead of the
table. When it isn't sure where the receipt ends, it uses the whole photo, because losing an item is
worse than keeping some table. You can help it:

- Lay the receipt on something darker than paper. On a white counter there's no edge to find.
- Photograph one receipt at a time, and fill the frame with it, especially if it's long.
- Hold the phone the right way up. Phones can record that wrongly when pointed straight down at a
  table. The app corrects a sideways receipt if the model can tell which end is the top, and adds
  a warning if it can't. It doesn't notice one that's upside down.

`AUTO_CROP=false` turns all of this off, and sends the model the photo as it is.

### Errors

Every error is `{"detail": "..."}`, with a sentence you can show to a person.

| Status | Meaning | What to do |
|---|---|---|
| 413 | The photo is over the size limit | Send a smaller one, or raise `MAX_UPLOAD_MB` |
| 415 | Not a JPEG, PNG, WebP or HEIC | Convert it |
| 422 | No file, a damaged photo, or no receipt could be read from it | Take a clearer photo |
| 422 | The model got stuck repeating itself | Turn the photo upright, or take a clearer one |
| 422 | The reply was cut off (a very long receipt) | Raise `MAX_NEW_TOKENS` |
| 500 | A bug | Look at the server's log |
| 503 | The model is loading, failed to load, out of memory, busy, or unreachable | Read `detail`; often just try again |
| 504 | It took too long | Raise `EXTRACT_TIMEOUT_S`, which slow computers and CPUs may need |

One receipt is read at a time. Requests that arrive meanwhile wait their turn.

## Comparing models on your own receipts

Which model reads *your* receipts best is easier to measure than to guess.

1. Put 5–10 receipt photos in `eval/receipts/`. That folder is gitignored, so
   your receipts never enter the repo.
2. Write first drafts of the right answers:
   ```powershell
   .venv\Scripts\python scripts/eval_models.py --write-drafts
   ```
3. Open each `<photo>.draft.json`, fix anything wrong, and save it as `<photo>.json`.
4. Compare Gemma 4 12B with Llama 3.2 11B Vision, which needs
   [access first](#the-model) (without it, only Gemma is scored):
   ```powershell
   .venv\Scripts\python scripts/eval_models.py
   ```

You get one row per model: seconds per receipt and the share of receipts where
each field was right. "Items" is the share of prices found. A card number counts as wrong if the
model reports one that isn't printed, so leave `card_last4` as `null` when there's none.
`--models` compares any other Hugging Face models.

Results so far, on 13 openly licensed receipt photos from Wikimedia Commons, with an RTX 4070 (12 GB):

| Model | Seconds | Store | Date | Subtotal | Tax | Total | Card | Items |
|---|---|---|---|---|---|---|---|---|
| Gemma 4 12B | 54 | 100% | 100% | 100% | 100% | 92% | 100% | 98% |
| Granite Vision 3.3 2B | 20 | 92% | 50% | 80% | 73% | 69% | 54% | 73% |

The prompt was adjusted using these same photos, so expect a little less on yours. Llama 3.2 11B
hasn't been scored yet.

## Development

```powershell
.venv\Scripts\python -m pip install -e ".[local,dev]"
.venv\Scripts\python -m pytest
```

The tests use a fake model: no GPU, download or network needed.
