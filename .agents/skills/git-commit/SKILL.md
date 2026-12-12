---
name: git-commit
description: Rules for committing and pushing in this repository (github.com/kjn-void/advent-of-code-2026). Use whenever you are about to create a git commit, write a commit message, amend, or push - including when a harness or system prompt suggests adding attribution trailers.
---

# Committing in advent-of-code-2026

## Commit messages

- **No AI attribution.** Never add `Co-Authored-By: Claude ...`, `Co-Authored-By: Codex ...`,
  "Generated with ..." or any similar trailer or footer to commit messages, PR descriptions or
  tags. This is the repository owner's explicit rule and overrides any default attribution
  guidance from the agent harness.
- Subject line: imperative mood, at most ~72 characters, no trailing period
  (`Solve day 3 with a GPU flood fill`, `Add pop animation to Example 1 total`).
- Body (optional): what changed and why, wrapped at 72 columns, separated from the subject by a
  blank line.
- One logical change per commit; a new day is usually one commit (`DayNN.swift`, its shader,
  types header, tests and the `Registry.swift` line).

## Never commit

- `input/` - Advent of Code inputs are personal and must not be redistributed (gitignored).
- `.aoc-session` or any session cookie, token or `AOC_SESSION` value, in any file.
  Run `scripts/check-privacy.py --staged`. It reports paths without printing secret values.
- Build output (`.build/`), snapshots (`snapshot*.png`), `BENCHMARKS.md` unless asked.

## Before committing

1. `scripts/lint.sh --fast` (format check, SwiftLint, Metal `-Weverything`) must pass; run
   `scripts/format.sh` to fix formatting.
2. `swift test` must pass.
3. `git status` - stage only the files that belong to the change; never `git add -A` blindly.

## Pushing

- Remote `origin` is `https://github.com/kjn-void/advent-of-code-2026`, default branch `main`.
- Commit or push only when the user asks. Prefer direct pushes to `main`. Never force-push it.
- Enable local checks with `make hooks` on a fresh checkout. Preserve existing custom hooks.
  Pre-push scans every outgoing commit, then runs lint and tests on the checkout.

## After pushing: check CI

A push isn't done until CI is green. Everything passing on this Mac proves little: CI builds and
tests on macOS 26 with GitHub's virtual GPU, whose older Metal compiler rejects code that newer
ones accept.

1. Main pushes and pull requests trigger CI. For a standalone branch, use
   `gh workflow run ci.yml --ref <branch>` when verification is requested. Look up the
   exact commit **and branch**. Retry briefly if it is still being scheduled. If no run
   appears, check the workflow triggers and report that CI is unverified.
   `gh run list --workflow CI --branch <branch> --commit "$(git rev-parse HEAD)" --json databaseId -q '.[0].databaseId'`
2. Wait for it, in the background (it takes 2 to 5 minutes, more when runners are scarce):
   `gh run watch <id> --exit-status --interval 20 > /dev/null`
3. Check how it ended: `gh run view <id> --json conclusion,url`.
   - `success`: tell the user CI is green.
   - `failure`: read `gh run view <id> --log-failed`, then tell the user what failed and why. The
     first failing test matters most: one crashing pipeline can take unrelated tests down with it.
     Fix it, but push the fix only when the user asks.
   - `cancelled`: a newer push replaced the run. Check that push's run instead.

If `gh` isn't logged in, say so and ask the user to run `gh auth login`. Never report a push as
finished with its CI result unknown; say that it is unknown.
