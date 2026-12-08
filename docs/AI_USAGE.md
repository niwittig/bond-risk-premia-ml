# Use of generative AI

The course allows generative AI and requires this disclosure.

**Tool.** Claude Code (Anthropic), model Claude Opus 5.5, run in Claude's cloud workspace,
started from the Claude app and directed by the student through the course brief in
`capstone/claude_code_instructions.md` (project files) and follow-up messages.

**What the AI did.**

| Task | AI contribution |
|---|---|
| Code | Wrote the repository: data download and construction (`src/data/`), models (`src/models/`), forecasting engine, evaluation, economic value, interpretability, report generation, tests, Colab notebook, `run_all.sh`. |
| Debugging | Ran the unit tests and an end-to-end check of the whole pipeline on clearly labelled synthetic data (`tests/synthetic.py`) before any real data were used; fixed the bugs found. |
| Documentation | Drafted README, `DECISIONS.md`, `DEFENSE_NOTES.md`, this file and the auto-generated `RESULTS_SUMMARY.md`. |
| Data | Wrote download scripts that fetch every file from its official source and hash it in `data/raw/MANIFEST.csv`. The AI did not create, edit or simulate any data used for reported results. |

**What the AI did not do.** It did not write the manuscript or the slides. Paper values in
Table R3 (`config/paper_values.yaml`) are copied from the published paper, not generated.

**Limits observed.** The first coding session had no network access to the data sources
or the paper, so paper details marked **[verify]** in `docs/DECISIONS.md` were implemented
from the brief and general knowledge of the paper and then checked against the PDF in a
later session.

**Responsibility.** The student reviewed the code, the design decisions and all outputs,
and is responsible for the submitted work and every number in it.

## Session log

| Date | Session | Work |
|---|---|---|
| 2026-12-08 | Claude Code (cloud) | Repository, models, engine, evaluation, tests, synthetic end-to-end check, documentation. |
