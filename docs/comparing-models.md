# Comparing models on your own receipts

Which model reads *your* receipts best is easier to measure than to guess. Run these commands from the
project's folder, with the virtual environment active and the `local` extra installed.

1. Put 5 to 10 receipt photos in `eval/receipts/`. Git ignores that folder, so your receipts never enter the
   repository.

2. Let the default model write first drafts of the right answers:

   ```bash
   python scripts/eval_models.py --write-drafts
   ```

3. Open each `<photo>.draft.json`, compare it with the photo, fix anything wrong, and rename it to
   `<photo>.json`. If no card number is printed, leave `card_last4` as `null`.

4. Compare the models:

   ```bash
   python scripts/eval_models.py --models google/gemma-4-12B-it ibm-granite/granite-vision-3.3-2b
   ```

`--models` takes any Hugging Face vision models. Without it, the script compares Gemma 4 12B with Llama 3.2 11B
Vision, which is gated: accept its license and log in first, or only Gemma is scored.

## Reading the results

You get one row per model.

- **sec/receipt** is the average time.
- **merchant, date, subtotal, tax, total** are the share of receipts where that field was right. Store names
  match despite case, punctuation or extra words, and dates ignore the time.
- **card** counts as wrong if the model reports a number that isn't printed.
- **items** is the share of prices found.

A receipt the model fails on scores zero. Fields your answer leaves blank aren't scored, except the card.
