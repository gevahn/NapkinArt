# Contributing to Napkin Art

Thanks for helping improve Napkin Art. The project is pre-release, so focused bug
fixes and small, testable improvements are the easiest changes to review.

## Before opening a change

- Search existing issues and keep each change focused on one concern.
- Do not commit model weights, generated projects, logs, API keys, or local
  configuration.
- For GPU-specific work, include the operating system, GPU, driver/runtime, and
  selected `NAPKIN_ART_BACKEND` in the description.
- Add or update tests when behavior changes.

## Local checks

Run the checks that apply to your change:

```powershell
python -m unittest discover -s tests
python main.py --smoke
.\NapkinArt.cmd --dry-run --no-launch
```

The full smoke test requires the platform dependencies. Tests that only cover
the data model and orchestration should remain lightweight where possible.

## Pull requests

Explain the user-visible outcome, note any hardware-specific behavior, and list
the checks you ran. Screenshots are useful for UI changes, but make sure they do
not contain private manuscripts, generated projects, usernames, or local paths.
