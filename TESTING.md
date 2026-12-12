# Mandatory Regression Testing Policy

All substantive code changes in **WeaselLM** must follow these rules:

1. **Reproduce before fixing**: Whenever possible, write a failing regression test that reproduces a bug before fixing it.
2. **Test new features**: Every new node, operator, or model capability must include corresponding unit/integration tests.
3. **Targeted then full suite**: Run targeted tests first, then run the full `pytest -q` suite.
4. **No weakening assertions**: Never delete tests, lower assertion thresholds, or widen numerical tolerances to mask failures.
5. **Model math changes**: Verify forward pass, backward gradients, and numerical equivalence.
6. **Weight-sharing changes**: Verify `Parameter` object identity, static parameter counts, and `state_dict` / checkpoint compatibility.
7. **Training changes**: Run a small-scale end-to-end training test.
8. **Report exact counts**: Every delivery report must state `passed`, `failed`, `skipped`, and elapsed duration.
9. **Honest status**: Never claim unexecuted tests have passed.
10. **CI enforcement**: `.github/workflows/ci.yml` automatically runs `pytest -q` on every `push` and `pull_request` to `main`.

> Standard CPU tests run on every commit; GPU-specific and large-scale training runs are executed separately.
