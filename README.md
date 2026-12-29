# MimicScribe Gemini API Proxy

This is the Cloudflare Worker that sits between the [MimicScribe](https://mimicscribe.app) desktop app and Google's Gemini API. The code is published here so you can see exactly what happens to your data in transit.

## What this proxy does

1. **Authenticates** the request (trial device ID hash or license key)
2. **Drops every header except `Content-Type`, `Accept`, and `Content-Length`** before forwarding to Google. The device ID, license key, feature name, meeting ID, and IP address are not sent.
3. **Forwards the request body** to `generativelanguage.googleapis.com` without logging or storing it
4. **Returns the response** to the client, passing through only `content-type` and `content-length` headers

## When the request body is held in memory

Most bodies stream straight to Google. Two kinds are read into memory first, and discarded when the request ends:

- **Live meeting requests** (`assistant` and `assistantSubtask` on `gemini-3.1-flash-lite`, up to 256 KB). The proxy parses the JSON to replace MimicScribe's fixed instructions (`systemInstruction`) with a reference to a copy cached at Google. Only that instruction text is cached, for up to an hour at a time. The transcript is in `contents`, which is passed on unchanged. The code is `src/gemini-cache.ts`, the same file production runs.
- **Free-tier dictation requests**, to enforce a 256 KB size limit.

## What gets logged

Each request logs one structured metadata line. Refused requests, errors, and changes to the instruction cache log a similar line:

```
[gemini] OK model=gemini-3.1-flash-lite feature=meeting auth=trial id=a1b2c3d4 bytes=41800 authMs=12 geminiMs=834 totalMs=846 status=200
```

No request body, response body, or transcript content appears in logs.

## Data flow

```
MimicScribe App
    |
    |  POST /api/gemini/v1beta/models/gemini-3.1-flash-lite:generateContent
    |  Headers: X-Device-Id, X-Feature, Content-Type
    |  Body: { transcript text, prompt }
    |
    v
+------------------------------------------+
|  This Cloudflare Worker                  |
|                                          |
|  1. Parse auth from headers              |
|  2. Validate path against allowlist      |
|  3. Swap fixed instructions for a cached |
|     copy (live meeting requests only)    |
|  4. Forward the body to Google           |
|  5. Check rate limits and caps; abort 4  |
|     if refused                           |
|  6. Return response to client            |
|                                          |
|  Bodies are never logged or stored.      |
+------------------------------------------+
    |
    |  POST https://generativelanguage.googleapis.com/...
    |  Headers: Content-Type, Accept, Content-Length
    |
    v
Google Gemini API
```

Steps 4 and 5 run at the same time, so a request that ends up refused may already have reached Google.

## Trial token counting

For free-tier users, the Gemini response body is piped through a `TransformStream` that scans each chunk for token counts as it passes through to the client. The chunks are forwarded unchanged. Only the integer counts are kept, for budget tracking.

Licensed users in this open-source extract are not scanned. Production additionally tracks a monthly token budget for licensed users, which adds the same inline-scan logic to the licensed-user response path; the privacy guarantee is the same — chunks pass through unchanged and only the integer count is retained.

## Durable Object state

For trial users, the `checkAndIncrement` call to the Durable Object includes the `deviceId`, `meetingId` (if present) and `actionId` (if present — a random per-action id the client mints so a retry after a transient failure is counted once). The DO uses these to enforce per-meeting caps (e.g., one summary per meeting per device) and to de-duplicate retries. The DO stores these identifiers for cap tracking only and does not send them to any external service. Production clears recent meeting and action IDs after about a week of further use, and deletes the whole record about a year after the app last makes contact. The DO does not receive or store any transcript content.

## Production differences

This repository is an extract of our production SvelteKit deployment, not the deployed code itself. How headers, request bodies, instruction caching, and responses are handled matches production. Billing and abuse checks are simplified here: production also verifies a signed device token, applies more limits to new devices, and records anonymous usage totals (feature, model, token counts) for 90 days. None of those read or store transcript text.

The production Worker also serves separate endpoints for license validation (Stripe), checkout, analytics, and crash diagnostics. These endpoints are not part of the Gemini proxy path and are not included in this repository. License validation specifically runs from a dedicated `/api/validate-license` endpoint triggered by the client — not from the proxy path itself, so no third-party traffic ever originates from a request that proxies transcript content.

Production additionally tracks a monthly token budget for licensed users (this extract does not). The privacy property is the same as for the trial path — chunks pass through unchanged and only the integer token count is retained.

## License

MIT
