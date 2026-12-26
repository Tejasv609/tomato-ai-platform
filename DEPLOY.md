# Deploying Tomato AI Platform (free tier, ~15 minutes)

Target: a public live URL + public GitHub repo for the AccioJob
submission, submitted **Friday 25 Dec evening** (hard deadline 26 Dec
23:59 IST). Everything here is free-tier; no card required.

## 1. Create the public GitHub repo (you do this)

1. On github.com: **New repository** → name e.g. `tomato-ai-platform`
   → **Public** → do not add a README (this folder already has one).
2. In this folder:

```bash
git init
git add .
git commit -m "Tomato AI Platform — AccioJob Round 2 (Scale)"
git branch -M main
git remote add origin https://github.com/<your-username>/tomato-ai-platform.git
git push -u origin main
```

Check `.gitignore` covers `.env`, `*.db`, `__pycache__/` before pushing —
no API keys may ever reach the repo (keys go in Render env vars only).

## 2. Deploy on Render (free web service)

1. render.com → sign in with GitHub → **New +** → **Blueprint**.
2. Pick the `tomato-ai-platform` repo. Render reads `render.yaml`:
   Python web service, free plan, health check `/healthz`.
3. When prompted for env vars, set:
   - `ENABLE_EVAL_HOOKS=1` (already in the blueprint — AccioJob's
     automated tests need the test hooks live).
   - `OPENAI_API_KEY` — your OpenAI key.
   - `GROQ_API_KEY` — your Groq key (free tier at console.groq.com).
   - `GEMINI_API_KEY` — optional third provider (free tier at
     aistudio.google.com).
   - `DATABASE_URL` — optional; see step 3.
4. **Apply / Create** and wait for the first deploy to go green
   (build ~2–4 min). Note the URL, e.g.
   `https://tomato-ai-platform.onrender.com`.

Configure **at least two real providers** (Groq + Gemini is the
free pair — both free tiers, no card; OpenAI's API needs billing,
so leave `OPENAI_API_KEY` blank unless you already have credit). With zero keys the gateway still runs on the built-in
mock providers and every automated check passes, but the brief expects
≥2 real providers on the live link.

## 3. Database choice

- **Simplest:** leave `DATABASE_URL` unset. The gateway uses a SQLite
  file on Render's free-tier disk. Fine for evaluation, but the disk
  is ephemeral: teams/traces reset on every redeploy or restart.
- **Recommended (still free):** create a free Postgres at
  [neon.tech](https://neon.tech) (supports pgvector) and set
  `DATABASE_URL` to its connection string
  (`postgresql://...?sslmode=require`). The gateway then uses the
  pgvector semantic-cache backend automatically (`CACHE_BACKEND=auto`)
  and data survives restarts. Render's own free Postgres also works
  but expires after its free window; Neon is the safer free option.

## 4. Verify the live URL before submitting

From this folder (stdlib only, no install needed):

```bash
python verify_live.py https://tomato-ai-platform.onrender.com
```

This mimics AccioJob's automated tests: eval hooks, chat shape,
streaming, tool calls, chaos fallback, budget/RPM 429s, PII redaction
(English + Hindi), cache hit + cross-team isolation, schema-valid
output, shadow traffic, refund agent, dashboard. **All checks must
PASS** before you submit. If the first run fails on a timeout, the
free instance was probably cold-starting — run it again.

Also open `https://tomato-ai-platform.onrender.com/dashboard` once to
see traces/spend rendering on the live deployment.

## 5. Keep the free instance warm during test windows

Render free web services spin down after ~15 minutes without traffic;
the next request then takes ~30–60 s (cold start), which can look like
a failure to an automated tester with a short timeout.

- During any window when AccioJob might test (submission evening,
  walkthrough slot), ping `/healthz` every ~10 minutes. Options:
  - a free uptime pinger (e.g. cron-job.org, UptimeRobot free) pointed
    at `https://tomato-ai-platform.onrender.com/healthz`;
  - or simply open the dashboard in a tab and refresh periodically.
- Submit on **Friday 25 Dec evening** so the live link is fresh, and
  re-run `verify_live.py` once more right before submitting.
- Keep the link live until **31 Jan 2027** per the brief (results
  11 Jan 2027). Free-tier spin-down between test windows is fine as
  long as the service wakes on request.

## 6. Submit

In the AccioJob submission form provide:

- **Live link:** `https://tomato-ai-platform.onrender.com`
  (base URL; `/dashboard` for the human view).
- **GitHub repo:** `https://github.com/<your-username>/tomato-ai-platform`
  (public).
- Then complete the walkthrough within the window AccioJob gives you
  (link arrives within 24 h of submitting; 48 h to take it).
  `WALKTHROUGH.md` has the probe answers.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| First request hangs ~60 s | Free-tier cold start | Warm with `/healthz`; re-run verify |
| `/api/eval/team` 404 | `ENABLE_EVAL_HOOKS` not `1` | Set env var, redeploy |
| Only `mock`/`mock2` in `/api/eval/providers` | Provider keys missing | Set `OPENAI_API_KEY`/`GROQ_API_KEY`, redeploy |
| Data vanished after redeploy | SQLite on ephemeral disk | Set a Neon `DATABASE_URL` (step 3) |
| 502 `provider_error` on chat | All configured providers failing (bad key/quota) | Check keys in Render env; chaos check in verify_live isolates fallback |
