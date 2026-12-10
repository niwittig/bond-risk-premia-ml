# Use of generative AI

The course allows generative AI and requires this disclosure.

**Tools.**

- **Anthropic Claude Code** (model Claude Opus 5.5), run in Claude's cloud workspace,
  started from the Claude app and directed by the student through the course brief in
  `capstone/claude_code_instructions.md` (project files) and follow-up messages. It wrote
  and debugged the repository.
- **OpenAI ChatGPT** reviewed the paper, the course requirements and the results, and
  drafted the first version of the manuscript.
- **Anthropic Claude** (model Claude Opus 5.5) checked every number in the manuscript,
  slides and presentation script against the repository outputs and revised the text and
  figures against the course guidelines and rubric.

**What the AI did.**

| Task | AI contribution |
|---|---|
| Code | Wrote the repository: data download and construction (`src/data/`), models (`src/models/`), forecasting engine, evaluation, economic value, interpretability, report generation, tests, Colab notebook, `run_all.sh`. |
| Debugging | Ran the unit tests and an end-to-end check of the whole pipeline on clearly labelled synthetic data (`tests/synthetic.py`) before any real data were used; fixed the bugs found. |
| Documentation | Drafted README, `DECISIONS.md`, this file and the auto-generated `RESULTS_SUMMARY.md`. |
| Data | Wrote download scripts that fetch every file from its official source and hash it in `data/raw/MANIFEST.csv`. The AI did not create, edit or simulate any data used for reported results. |

**Manuscript and slides.** ChatGPT drafted the first version of the manuscript. Claude
then checked every reported number against the files in `results/`, revised the text and
figures against the course guidelines and rubric, and corrected the inconsistencies it
found between the repository, the manuscript, the slides and the presentation script. All
empirical values come from this repository or from the paper, not from the AI tools.

**What the AI did not do.** It did not create, edit or simulate any data used for reported
results. Paper values in Table R3 (`config/paper_values.yaml`) are copied from the
published paper, not generated.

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
| December 2026 | ChatGPT | Reviewed the paper, course requirements and results; drafted the first manuscript. |
| 2026-12-08 to 2026-12-09 | Claude | Checked manuscript, slides and script against the repository; revised text and figures; consistency fixes in the repository docs. |
