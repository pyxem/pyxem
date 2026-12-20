# pyxem AI Policy

pyxem welcomes contributions produced with the help of AI assistants. This file
describes the shared practices that help us review them effectively. We ask
contributors to review, understand, and take full responsibility for every submitted
line, regardless of whether AI tools were used.

For background on reviewer effort and review-efficient contribution practices, see
HyperSpy's `Coding with AI assistants
<https://hyperspy.org/hyperspy-doc/current/dev_guide/coding_with_ai.html>`_. This is
recommended background, not an additional pyxem policy requirement.

## Rules

- **R1 Attribution.** Every commit produced with AI assistance carries the git
  trailer `Assisted-by: <tool>:<model>` (the Linux kernel convention), naming
  the tool you interact with directly, not a wrapper around it.
- **R2 `Co-authored-by:` is for humans.** Commits must not carry
  `Co-authored-by:` trailers naming AI tools. The commit-msg hook and pull-request
  CI check screen for those trailers.
- **R3 Disable auto-injection.** Configure your tool so it does not add AI
  co-author trailers. For OpenCode, check skill and plugin configurations.
- **R4 Disclosure.** Declare AI assistance in the pull-request template.
- **R5 Responsibility.** The contributor reviews, understands, and takes full
  responsibility for every submitted line. AI-assisted contributions meet the
  same quality bar as any other contribution.

## Enforcement

- The `check-ai-co-author` pre-commit hook runs at the commit-msg stage.
- `.github/workflows/compliance.yml` runs the `ai-trailers` job. Contributors
  remain responsible for adding the required `Assisted-by:` trailer and
  declaring AI assistance in the pull request.
