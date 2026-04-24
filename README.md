# Claw4Science Skill Rubric Eval Kit

[![Project Website](https://img.shields.io/badge/Claw4Science-Project_Website-0A7F5A?style=flat-square&logo=googlechrome&logoColor=white)](https://claw4science.org/)
[![Paper](https://img.shields.io/badge/bioRxiv-Paper-B31B1B?style=flat-square&logo=readthedocs&logoColor=white)](https://www.biorxiv.org/content/10.64898/2026.03.30.715118v1)
[![License: MIT](https://img.shields.io/badge/License-MIT-1F6FEB?style=flat-square)](./LICENSE)


This repository is the evaluation component of **Claw4Science**, a dataset and platform for the OpenClaw scientific agent ecosystem.

Claw4Science organizes a fragmented landscape of scientific agent projects and skills into a structured resource for ecosystem analysis and practical discovery. This release kit packages the **skill quality evaluation pipeline** used in our study, so that a user can evaluate one skill or batch-evaluate a small bundled subset with the same rubric and scripts.

## Scope of This Release

The full Claw4Science dataset contains far more projects and skills than are convenient for a lightweight public release. To keep this repository compact and easy to distribute, this kit includes:

- the core evaluation scripts
- the manifest used by the batch runner
- a **small bundled subset of 4 skills** from `Imbad0202/academic-research-skills`

The retained bundled skills are:

- `academic-paper`
- `academic-paper-reviewer`
- `academic-pipeline`
- `deep-research`

This means the release kit is suitable for:

- reproducing the evaluation workflow
- testing the rubric on real skills
- running small-scale demos and sanity checks

It is **not** intended to mirror the full Claw4Science skill collection inside this lightweight release repository.

## What This Kit Contains

- `scripts/evaluate_skill_rubric.py`
  - Evaluates a single skill directory or `SKILL.md`.
- `scripts/run_skill_rubric_batch_parallel.py`
  - Runs the evaluator in parallel over the bundled manifest.
- `public/skill-survey-data.json`
  - Manifest of the bundled skill subset used by the batch runner.

## Evaluation Rubric

Each skill is evaluated with a **13-item binary rubric**.

- **5 hard checks** are scored automatically:
  - `H1` Naming: checks whether the skill folder and declared name follow a clean, standardized naming format.
  - `H2` YAML Schema: checks whether the YAML frontmatter is present, valid, and includes required metadata fields.
  - `H3` Limits: checks whether the skill stays within basic length and description-size limits.
  - `H4` Dead Links: checks whether external links in the skill are still reachable.
  - `H5` AST Check: checks whether supported code files and fenced code blocks are syntactically valid.
- **8 soft checks** are scored with an LLM-as-a-judge setup:
  - `S1` Triggers: checks whether the skill clearly says when it should be used.
  - `S2` Perspective: checks whether the skill is written in a consistent objective instruction style.
  - `S3` Coherence: checks whether the skill covers one focused and coherent unit of work.
  - `S4` Signal-to-Noise: checks whether the content is high-signal rather than generic filler.
  - `S5` Procedural: checks whether the workflow is presented as a clear procedure the agent can follow.
  - `S6` Default Path: checks whether the skill provides sensible default decisions instead of leaving key choices underspecified.
  - `S7` Example: checks whether the skill includes concrete examples of expected inputs and outputs.
  - `S8` Validation: checks whether the workflow ends with explicit verification or quality-control guidance.

The guiding principle is simple: effective skills should be **concise, standardized, and readily reusable**.

In the Claw4Science study, the semantic soft checks were independently scored by GPT-5.4, Claude Sonnet 4.6, and Gemini 3.1 Flash-Lite, with final labels assigned by majority vote. On a benchmark set of 100 skills, this scheme achieved **92.63% agreement** with human expert judgments.

## Full-Scale Results

Before creating this lightweight release kit, we applied the same evaluation pipeline to the full Claw4Science skill collection, covering roughly 2,100 skills. Two overview figures from that larger evaluation are included here for reference.

### Sequential Filtering Waterfall

This figure shows how many skills remain after each rubric criterion is applied in sequence.

![Sequential filtering waterfall](assets/results/skill-rubric-criterion-waterfall.png)

## Requirements

### Python

- Python 3.10+
- `PyYAML`

Install dependencies with:

```powershell
python -m pip install -r requirements.txt
```

### Runtime

- `node` on `PATH` if you want JavaScript syntax validation for `H5`
- `OPENROUTER_API_KEY` if you want to run the 8 soft checks

Set the API key in PowerShell with:

```powershell
$env:OPENROUTER_API_KEY = "YOUR_KEY"
```

You can also copy values from `.env.example`.

## Quick Start

Run a single skill with hard checks only:

```bash
python scripts/evaluate_skill_rubric.py path/to/skill --skip-llm --skip-links
```

Run a single skill with both hard and soft checks:

```bash
python scripts/evaluate_skill_rubric.py path/to/skill --model google/gemini-3.1-flash-lite-preview
```

Run batch evaluation over the bundled subset with hard checks only:

```bash
python scripts/run_skill_rubric_batch_parallel.py --jobs 4 --skip-llm --skip-links
```

Run batch evaluation over the bundled subset with Gemini:

```bash
python scripts/run_skill_rubric_batch_parallel.py --jobs 4 --model google/gemini-3.1-flash-lite-preview --skip-existing-complete
```

## Output Layout

By default, reports and logs are written to:

- `docs/skill-rubric-reports`
- `logs/skill-rubric-batch/<timestamp>`

Each report is saved as JSON and includes:

- hard-check results
- soft-check results when LLM judging is enabled
- summary scores
- metadata such as source skill path, model, and evaluation timestamp

## Notes

- `--skip-llm` runs only the 5 hard checks.
- `--skip-links` disables dead-link probing for `H4`.
- `--skip-existing-complete` is useful for resuming interrupted batch runs.
- The batch runner forwards unknown flags directly to `evaluate_skill_rubric.py`.
