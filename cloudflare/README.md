# Hosted chat service

The Worker source is in [worker.js](worker.js). It is deployed as `oblivion-chat-api` on the `melodystryx.workers.dev` subdomain.

## Bindings

- `AI`: Cloudflare Workers AI.
- `PER_IP`: rate limit, 5 requests per 60 seconds per client IP.
- `GLOBAL_LIMIT`: rate limit, 12 requests per 60 seconds per Cloudflare location.

The Worker uses `@cf/openai/gpt-oss-20b`, streams text, caps output at 512 tokens, and accepts at most 20 messages / 12,000 combined characters.

The endpoint is public and rate-limited, not authenticated. Keep the limits in place and add proper user authentication before broader distribution. The desktop client contains no provider credentials.

## Routes

- `GET /health`: service health and model identifier.
- `POST /chat`: accepts `{ "messages": [{ "role": "user" | "assistant", "content": "..." }] }` and streams Server-Sent Events.

Cloudflare binding configuration is applied at deployment time through the account API; the binding definitions are documented in the implementation plan.
