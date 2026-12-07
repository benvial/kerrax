# Contributing to kerrax

Thanks for your interest. kerrax is young: its API still changes between releases
and its design moves quickly. Contributions are welcome, within the limits below.

## What helps most right now

- **Bug reports.** A small script that runs on its own, the output you expected
  and the output you got, and your platform and kerrax version (or commit).
- **Validation cases.** kerrax compared with another solver, an analytic result
  or a measurement, with the smallest script that shows a disagreement.
- **Documentation fixes**: typos, unclear steps, broken links.

## Before writing code

Open an issue first and wait for a reply before starting a pull request,
especially for anything larger than a small fix. A change may conflict with work
in progress, and an idea may be implemented in a different way, or declined.
Talking it over first saves your time.

## Pull requests

1. Fork the repository, branch from `main`, and link the pull request to its
   issue. Draft pull requests are fine.
2. Set up and run the checks that CI runs:

   ```bash
   uv sync
   just lint
   just ty
   just test     # unit tier
   just verify   # verification tier, a few minutes
   ```

3. Write formulas as LaTeX math, never as plain text.
4. Add a test for each change in behaviour, and keep each pull request to one
   change.

## Licence

kerrax is under the [MIT licence](LICENSE), and contributions are accepted
under the same licence.

## Code of conduct

Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md).

## Coding agents

You may use AI coding tools. You are responsible for every line you submit:
read it, run it, and be ready to explain it.
