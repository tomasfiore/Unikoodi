# Contributing

Thanks for helping. A few conventions keep the project easy to work on:

- **Keep the core dependency-free.** `unikoodi.unit` must import nothing outside the
  standard library; heavier features live in their own subpackage behind a pip extra and
  import their dependencies lazily or at module level of that subpackage only.
- **Units are immutable.** New operations return new Units.
- **Don't break `.unit` files or checkpoints.** If the header or checkpoint layout changes,
  bump its format number and keep reading the older one (`emotion/model.py:load` shows how).
- **Tests next to features.** Add tests under `tests/`; tests for optional parts skip when
  their extra isn't installed. Run `python -m unittest discover -s tests -t .`.
- **Lint:** `ruff check src tests scripts examples`.
- **Data stays out of git.** Downloads, digested Units and models are regenerable and
  partly carry their own licences (see the README's Data section).

To report a bug, include the command or code, what you expected, what happened, and
`unikoodi --version`.
