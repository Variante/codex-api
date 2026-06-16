# codex-api

`codex-api` is a small Python server that exposes an OpenAI-compatible local API backed by your Codex / ChatGPT subscription. It reads the OAuth tokens created by `codex login`, refreshes them when needed, and proxies requests to the Codex backend.

Unofficial project. Not affiliated with OpenAI.

## Install

Requires Python 3.10+.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e .
```

Create the Codex auth file first:

```bash
codex login
```

## Run

```bash
codex-api
```

The server listens at `http://127.0.0.1:10531/v1` and does not require an API key for direct local clients by default. Browser CORS is disabled unless you explicitly allow origins.

Example request:

```bash
curl http://127.0.0.1:10531/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gpt-5.2","messages":[{"role":"user","content":"hello"}]}'
```

Use any OpenAI-compatible client with:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:10531/v1", api_key="unused")
response = client.chat.completions.create(
    model="gpt-5.5",
    messages=[{"role": "user", "content": "hello"}],
)
print(response.choices[0].message.content)
```

## Network Access

The proxy forwards requests using your local account credentials. Keep it on loopback unless you add access controls.

```bash
codex-api --host 0.0.0.0 --allow-cidr 192.168.1.0/24 --api-key local-key
```

Non-loopback binds require both `--allow-cidr` and `--api-key`. `--allow-cidr` restricts source IPs and validates the `Host` header. `--api-key` requires clients to send `Authorization: Bearer <key>`.

Use a high-entropy API key for shared or browser-accessible deployments; `local-key` is only a placeholder in the examples.

If you need a browser app to call the proxy, also configure trusted CORS origins. CORS requires an API key:

```bash
codex-api --api-key local-key --allow-origin http://localhost:3000
```

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness check |
| `GET` | `/v1/models` | Available model list |
| `POST` | `/v1/chat/completions` | OpenAI-style chat completions |
| `POST` | `/v1/responses` | Codex Responses passthrough |

## Common Options

```bash
codex-api --help
codex-api --models gpt-5.2,gpt-5.3-codex
codex-api --auth-file /path/to/auth.json
codex-api --instructions "Be concise."
codex-api --api-key local-key --allow-origin http://localhost:3000
```

## Development

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
pytest
```

The unit tests run offline. End-to-end use requires a real `~/.codex/auth.json` and network access.


## License

MIT
