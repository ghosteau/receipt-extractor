# Architecture

How a photo becomes JSON, and why the code is built this way.

## The path of a photo

```mermaid
flowchart LR
    A[Upload] --> B[images<br>open, fix rotation]
    B --> C[framing<br>crop to the receipt]
    C --> D[backend<br>ask the model]
    D --> E[parsing + schema<br>read and tidy the reply]
    E --> F[validation<br>check the sums]
    F --> G[Receipt JSON]
```

| Module | Job |
|---|---|
| `api.py`, `__main__.py` | The HTTP API and the command line. Turn failures into plain messages. |
| `config.py` | Settings from environment variables and `.env`. |
| `images.py` | Opens JPEG, PNG, WebP and HEIC, and refuses everything else before decoding it. |
| `framing.py` | Finds the receipt in the photo with ordinary image processing. |
| `extractor.py` | Runs the steps in order, one receipt at a time, within a deadline. |
| `prompt.py` | What the model is told. |
| `backends/` | Where the model runs: `local` (Hugging Face, in this process) or `remote` (a model server). |
| `parsing.py`, `schema.py` | Turn the reply into a `Receipt`, and blank any value that can't be right. |
| `validation.py` | Adds the warnings. |
| `evaluation.py` | Scores a model against hand-checked answers. |

## Principles

- **A blank is better than a guess.** A made-up total is worse than a missing one, so whatever can't be read
  or can't be right becomes `null`.
- **Code checks the model.** Warnings are worked out from the numbers, never taken from the model's reply.
- **Never lose part of the receipt.** If cropping isn't certain, the whole photo is used.
- **Keep as little as possible.** Photos aren't stored, and card numbers are cut to 4 digits as they're read.

## Decisions

**The model runs on the user's own hardware.** Receipts are personal, and this keeps them on machines the
user controls. The cost is speed, and a little accuracy, compared with a hosted service.

**A backend does one thing: photo and prompt in, text out.** Prompting, parsing and checking are shared, so
supporting another way to run a model means writing one class with the members of `Backend`.

**The backend is chosen at startup, not in each request.** Accepting a server address in a request would let
any caller make this server contact any address.

**One receipt at a time.** Two at once can run a GPU out of memory. A lock in `Extractor` makes the second
wait, and its deadline includes the wait.

**Money is a string in JSON and a `Decimal` in Python.** Many clients read JSON numbers as floats, which can't
hold most amounts exactly.

**One bad value doesn't cost the whole receipt.** It's blanked, with a warning that names it.

**A reply that repeats itself is stopped.** On a photo it can't make out, a model may write the same item until
it runs out of room, which takes minutes. Thirty exact repeats end it with a clear error.

**No sample values in the prompt.** Small models copy them into the answer when they find nothing to read.

**Hugging Face's downloadable kernels are turned off.** Transformers 5 would otherwise download extra code and
run it when loading a model.

## Cropping

Models see a limited amount of detail. Gemma 4 couldn't read a 60-item receipt that filled a third of a
sideways photo, but got 56 of its 60 prices once it was cropped and turned.

`framing.py` looks for the sheet of paper, not the print. Earlier versions that looked for print cut the prices
off receipts with a wide gap before the price column. It uses only NumPy and Pillow, takes under 0.1 seconds,
and works the same for every model.

If the sheet is clearly wider than it is tall, the receipt is lying on its side, because print runs across the
narrow side. The model is then shown both ways of turning it and asked which way the letters point. Without a
single clear answer, the photo is left as it is and the result carries a warning.

It doesn't flatten creases, correct a tilt, or notice an upside-down receipt.

## Choice of model

The documented models are open-weights models from Google, IBM and Meta. Gemma 4 12B is the default because it
was the most accurate one measured (see [Accuracy](../README.md#accuracy)), fits on a 12 GB GPU, and needs no
account. Granite Vision 3.3 2B is the suggestion for CPUs, where Gemma is too slow. Llama 3.2 11B Vision needs a
license and a login, and hasn't been measured yet.

## Outside the scope, for now

Saving receipts, accounts, matching receipts to bank transactions, and analyzing spending.
