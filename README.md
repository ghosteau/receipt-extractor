# Receipt Extractor

[![CI](https://github.com/ghosteau/receipt-extractor/actions/workflows/ci.yml/badge.svg)](https://github.com/ghosteau/receipt-extractor/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A self-hosted HTTP API that turns a photo of a receipt into structured JSON: store, date, line items,
tax, total and payment method.

The vision model runs on hardware you control, whether that's an NVIDIA GPU, a CPU, an Apple GPU or a
model server you already have. Photos aren't stored, and they aren't sent to a third-party AI service.

- **Predictable output.** A fixed, documented schema. Money is always an exact decimal string.
- **Honest about doubt.** Unreadable fields are `null`, and `warnings` lists totals that don't add up.
- **Built for phone photos.** Finds the receipt, crops to it, and turns sideways ones upright.
- **Careful with card numbers.** Only the last 4 digits are ever kept.
- **Bring your own model.** Any Hugging Face vision model, or any OpenAI-compatible server.

## Example

<img src="tests/fixtures/sample_receipt.png" alt="A made-up receipt from Fresh Mart with four lines and a total of 7.69" width="300">

```bash
curl -F "file=@tests/fixtures/sample_receipt.png" http://127.0.0.1:8000/receipts/extract   # curl.exe in PowerShell
```

```json
{
  "merchant": {"name": "FRESH MART", "address": "123 Main St, Columbus, OH", "phone": null},
  "purchased_at": "2026-12-13T14:32:00",
  "currency": null,
  "items": [
    {"description": "WHOLE MILK 1GAL", "quantity": null, "unit_price": null, "total": "3.49", "category": "dairy"},
    {"description": "BANANAS", "quantity": null, "unit_price": null, "total": "1.27", "category": "produce"},
    {"description": "WHEAT BREAD", "quantity": null, "unit_price": null, "total": "2.99", "category": "bakery"},
    {"description": "SAVINGS", "quantity": null, "unit_price": null, "total": "-0.50", "category": "discount"}
  ],
  "subtotal": "7.25",
  "tax": "0.44",
  "total": "7.69",
  "payment": {"method": "card", "card_last4": "4821"},
  "warnings": []
}
```

## Quick start

You need Python 3.12 or newer. The default model also needs an NVIDIA GPU with at least 10 GB of memory
and about 25 GB of free disk. For anything else, see [Hardware and models](#hardware-and-models).

**Windows (PowerShell)**

```powershell
git clone https://github.com/ghosteau/receipt-extractor.git
cd receipt-extractor
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -e ".[local]"
.venv\Scripts\receipt-extractor
```

**Linux or macOS**

```bash
git clone https://github.com/ghosteau/receipt-extractor.git
cd receipt-extractor
python3.12 -m venv .venv
.venv/bin/python -m pip install torch torchvision   # with an NVIDIA GPU, add: --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -e ".[local]"
.venv/bin/receipt-extractor
```

The first run downloads the model (about 24 GB). After that, starting takes a minute or two.
Open <http://127.0.0.1:8000/docs> to upload a receipt and see the result in your browser.

## Usage

The commands below assume the virtual environment is active. Otherwise, put `.venv\Scripts\` or
`.venv/bin/` in front.

### HTTP API

| Endpoint | Purpose |
|---|---|
| `POST /receipts/extract` | Read a receipt. Upload the photo (JPEG, PNG, WebP or HEIC) as a form field named `file`. |
| `GET /health` | `loading`, `ready` or `error`, plus the backend, model and device in use. |
| `GET /docs` | Interactive documentation. `/openapi.json` can generate a client for most languages. |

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

One receipt is read at a time. Requests that arrive meanwhile wait their turn.

### Command line

```bash
receipt-extractor extract receipt.jpg   # print one receipt's JSON, without starting a server
```

### Python library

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

## Response format

| Field | Meaning |
|---|---|
| `merchant` | `name`, `address` and `phone`, as printed |
| `purchased_at` | `YYYY-MM-DDTHH:MM:SS`, or `YYYY-MM-DD` if no time is readable. Local time at the store. |
| `currency` | Three-letter code, such as `USD` |
| `items` | Each line's `description`, `quantity`, `unit_price`, `total` and `category`. Discounts have a negative `total`. |
| `subtotal`, `tax`, `total` | Decimal strings, such as `"3.49"` |
| `payment` | `method` (`cash`, `card`, `gift_card`, `mobile` or `other`) and `card_last4` |
| `warnings` | Anything worth checking by hand, such as items that don't add up to the subtotal. Worked out by code, not by the model. |

Any field can be `null` if it isn't printed or couldn't be read. `category` is one of `produce`, `dairy`,
`meat_seafood`, `bakery`, `pantry`, `frozen`, `beverages`, `snacks`, `alcohol`, `household`,
`personal_care`, `discount` or `other`.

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
| 504 | It took too long | Raise `EXTRACT_TIMEOUT_S` |

## Configuration

Settings are environment variables. You can also copy [`.env.example`](.env.example) to `.env` and edit it.

| Variable | Default | Purpose |
|---|---|---|
| `BACKEND` | `local` | `local` runs the model in this process. `remote` uses a model server. |
| `MODEL_ID` | `google/gemma-4-12B-it` | The Hugging Face model for `local` |
| `DEVICE` | `auto` | `auto`, `cuda`, `mps` or `cpu` |
| `QUANTIZATION` | 4-bit on NVIDIA, none elsewhere | `4bit`, `8bit` or `none` |
| `HF_TOKEN` | | Your Hugging Face token, only for gated models |
| `MAX_NEW_TOKENS` | `4096` | Longest reply. Enough for roughly 80 items. |
| `REMOTE_BASE_URL`, `REMOTE_MODEL` | | The server's address and model name for `remote` |
| `REMOTE_API_KEY` | | Only if that server needs one |
| `AUTO_CROP` | `true` | Crop to the receipt and turn sideways ones upright |
| `MAX_UPLOAD_MB` | `15` | Largest photo accepted |
| `EXTRACT_TIMEOUT_S` | `300` | Longest to spend on one receipt, in seconds |
| `HOST`, `PORT` | `127.0.0.1`, `8000` | Where the API listens |

## Hardware and models

**NVIDIA GPU (default).** Nothing to set. [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it) is
compressed to 4-bit and uses about 9 GB of GPU memory. It's Apache-licensed and needs no account.

**CPU.** The default model is far too slow here. Use a small one, and check its results by hand (see
[Accuracy](#accuracy)):

```ini
DEVICE=cpu
MODEL_ID=ibm-granite/granite-vision-3.3-2b
EXTRACT_TIMEOUT_S=1800
```

An 8-core desktop CPU takes about 2 minutes for a short receipt, and several times that for a long one.

**Apple GPU.** `DEVICE=auto` picks it up. Use a small model, as for CPU.

**Your own model server** (Ollama, llama.cpp, vLLM, LM Studio or a Hugging Face Inference Endpoint).
Install with `pip install -e .`, which leaves out PyTorch, then point to the server:

```ini
BACKEND=remote
REMOTE_BASE_URL=http://localhost:11434/v1
REMOTE_MODEL=llama3.2-vision
```

**Other Hugging Face models.** Set `MODEL_ID`. For a gated model, such as Meta's Llama 3.2 Vision, first
accept its license on the model's page, then run `hf auth login`. Meta doesn't license that model to
[people or companies based in the EU](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/USE_POLICY.md).

Real models have been run on Windows, on an NVIDIA GPU and on a CPU. The Apple GPU and remote server paths
are covered by automated tests only.

## Accuracy

Measured on 13 openly licensed receipt photos from Wikimedia Commons, with an RTX 4070 (12 GB):

| Model | Seconds per receipt | Store | Date | Subtotal | Tax | Total | Card | Items |
|---|---|---|---|---|---|---|---|---|
| Gemma 4 12B | 54 | 100% | 100% | 100% | 100% | 92% | 100% | 98% |
| Granite Vision 3.3 2B | 20 | 92% | 50% | 80% | 73% | 69% | 54% | 73% |

This is a small sample, and the prompt was tuned on the same photos, so expect somewhat lower scores on
yours. Granite often gives a card number that isn't on the receipt.
[Comparing models](docs/comparing-models.md) explains how to measure this on your own receipts.

### Taking a good photo

- Lay the receipt flat on something darker than paper. On a white counter there's no edge to find.
- Photograph one receipt at a time, and fill the frame with it.
- Keep it in focus and out of shadow, and hold the phone upright.

## Limitations

- Results are drafts. Models make mistakes, and not every mistake causes a warning.
- Long receipts are slow: about 2 to 4 minutes on the hardware above.
- Upside-down photos aren't detected. Sideways ones are, but a small model may not be able to turn them.
- There's no login and no encryption. See [Security](#security).

## Security

The API only accepts connections from the same computer by default. Setting `HOST=0.0.0.0` opens it to your
network, for example to upload from your phone. It has **no login**, so do that only on a network you trust,
and never expose it directly to the internet.

Please report vulnerabilities privately, as described in [SECURITY.md](SECURITY.md).

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) to set up and run the checks, and
[docs/architecture.md](docs/architecture.md) for how the code fits together and why.

## License

[MIT](LICENSE). The models have their own licenses, shown on their Hugging Face pages.
