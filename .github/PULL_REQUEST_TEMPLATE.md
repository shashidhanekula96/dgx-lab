## Summary

-

## Host tested

```text
# paste: uv run dgxlab doctor
```

## Test plan

- [ ] `uv run pytest -q -m "not live"`
- [ ] `uv run ruff check src tests && uv run ruff format --check src tests`
- [ ] `cd web && npm run lint && npm run build` (UI changes)
- [ ] `PLAYWRIGHT_START_SERVER=1 npx playwright test` (UI changes)
- [ ] No secrets / tokens committed

## Checklist

- [ ] First-party files keep the copyright + SPDX header
- [ ] No Spark/aarch64 hardcoded as a global requirement
- [ ] Endpoint changes respect the rules: loopback http, remote https, `allow_remote` on lab cards, keys from env only
- [ ] Docs updated (README, `docs/`, `.env.example`) and `CHANGELOG.md` under *Unreleased*
