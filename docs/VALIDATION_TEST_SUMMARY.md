# Validation Test Summary

## Status

Standalone validation is implemented at `POST /validation/start`. It validates an already-ingested dataset against structured constraints and does not invoke generation. The endpoint requires the configured bearer token and verifies that the dataset belongs to the authenticated local owner.

The original controlled test used four synthetic employee rows, three with deliberate age, department, or salary violations. The API returned `REJECT`, one valid record, three invalid records, and the identified violations. No real personal data was used.

## Current regression coverage

`backend/tests/test_hardening.py` currently covers:

- bearer-token enforcement and session/dataset owner checks;
- generation row-count and inspected input-shape bounds;
- separate field ranges on a combined prompt and fail-closed ambiguous ranges;
- blocking and cleanup when source identifier values overlap generated output;
- allowing synthetic PII-like values with a warning when no source overlap exists;
- separate output directories for two jobs in the same process.

Latest targeted run: **15 passed**. This focused suite does not replace a full end-to-end, concurrency, restart, or production-load test.

## Scope and limitations

Standalone validation accepts structured constraints and returns violations; prompt-based generation constraints use a separate natural-language parser. The parser now rejects ambiguous multi-field range associations instead of silently reporting a misleading pass.

Input size/shape bounds and bearer authentication are local prototype safeguards. The API uses a single shared token and one owner, with in-memory registries; it is not a multi-tenant identity or durable validation service.
