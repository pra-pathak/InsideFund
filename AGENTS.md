# Project rules

Read PRD.md before any task. It is the source of truth.

## Never
- Invent, mock or hard-code financial data in the app. If a file is missing, stop and ask. Synthetic data is allowed only inside tests/.
- Let the LLM calculate or supply a number.
- Commit API keys or .streamlit/secrets.toml.
- Silently drop holdings rows. Log every excluded row with a reason.
- Change a formula in PRD.md without asking.

## Always
- Work one phase at a time and stop for approval.
- Keep calculations in pure functions in src/, with no Streamlit imports.
- Add type hints, short docstrings and pytest tests.
- Run the tests before saying a task is done, and show the output.
- Check current official docs before choosing library APIs or model names.
- Store weights as decimals; format only in the UI.
- Append to AI_LOG.md after each phase: what was asked, what was built, what was wrong, how it was caught. Record only things that happened.
