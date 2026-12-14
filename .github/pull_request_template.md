## Summary

Describe the change and why it is needed.

## Changes

- [ ] Backend module changes
- [ ] Frontend UI changes
- [ ] Database migrations
- [ ] Tests added or updated
- [ ] Documentation updated

## Verification

- [ ] `ruff check src tests` and `ruff format --check src tests`
- [ ] `mypy src`
- [ ] `pytest --cov=localmind -m "not integration"`
- [ ] `pnpm lint`, `pnpm exec tsc --noEmit`, `pnpm test`, `pnpm build`
- [ ] `python scripts/audit_repo.py`

## Security & Privacy Checklist

- [ ] No hardcoded secrets, API keys, or personal documents
- [ ] No document content logged when `LOCALMIND_LOG_CONTENT=false`
- [ ] No automatic download of large models without user action
- [ ] Path traversal, SQL parameterization, and citation verification preserved
