# Groq API Setup for NusaInsight

## Automatic System Status Detection

NusaInsight automatically verifies Groq API availability on the **Home** page using a lightweight, cached server-side check (`client.models.list()`, cached for 5 minutes with zero chat-completion token consumption). No manual test button is required.

- **Active:** The API key is authenticated and the Groq API is reachable.
- **Disconnected:** Authentication failed (`401`/`403`) or the network could not reach Groq.
- **Unavailable:** `GROQ_API_KEY` is missing, rate-limited (`429`), or the `groq` library is not installed.

## 1. Create an API Key

1. Open https://console.groq.com/keys.
2. Sign in to your Groq account and generate a new API key.
3. Copy the key once created. Never place API keys in source code, screenshots, or Git commits.

## 2. Configure Streamlit Secrets

For local development, add these keys to `.streamlit/secrets.toml` next to `app.py`:

```toml
GROQ_API_KEY = "gsk_your_api_key_here"
GROQ_MODEL = "openai/gpt-oss-120b"
```

For **Streamlit Community Cloud**, open **App → Settings → Secrets**, paste the same TOML format, and restart the app.

`GROQ_MODEL` is optional and defaults to `openai/gpt-oss-120b` (used by **AI Assistant** and verified automatically on **Home**).

## 3. Official Documentation

- https://console.groq.com/docs/quickstart
- https://console.groq.com/docs/api-reference
- https://console.groq.com/docs/models
