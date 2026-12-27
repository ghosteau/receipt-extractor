# Security

## Reporting a vulnerability

Please don't open a public issue. On this repository's **Security** tab, choose **Report a vulnerability** to
send a private report. Include what you did, what happened, and the version or commit you used.

Fixes are made on the latest version only.

## What to know when running it

- **There is no login.** Anyone who can reach the API can use it. It only accepts connections from the same
  computer unless you change `HOST`. Never expose it directly to the internet: put it behind a proxy that
  handles logins and HTTPS.
- **Uploads are untrusted.** They're limited in size, and only JPEG, PNG, WebP and HEIC files are decoded.
- **Photos aren't stored** by this app. With `BACKEND=remote`, each photo is sent to the server you configured,
  so use one you trust, and HTTPS if it isn't on your own network.
- **Card numbers are cut to their last 4 digits** before anything is returned.
- **Secrets belong in `.env` or environment variables.** Git ignores `.env`.
- **Models are downloaded from Hugging Face.** Models that need their own code to run are refused.
