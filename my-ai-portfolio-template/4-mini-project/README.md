# Sales data analyst

## Problem and dataset

This app lets a manager ask natural-language questions about sales transactions
and inspect a transparent query plan and computed result. The sample is based on
the workspace-provided `sales_transactions.csv`; its original source and
provenance were not supplied. The bundled copy is in `data/sales_transactions.csv`.
Only the required analysis columns are retained; extra columns such as
salesperson names are dropped.

## AI workflow and prompts

1. The app validates the CSV and computes `revenue = units * unit_price` with
   pandas.
2. Groq receives the question, supported schema, and date range and returns a
   JSON query plan. No transaction rows are sent to the planner.
3. The app validates the plan and performs filtering, counts, totals, averages,
   grouping, sorting, and limits with pandas. No AI-generated code is executed.
4. For non-empty results, only the query plan, matched-row count, and limited
   aggregate result table are sent to Groq for a short explanation and two
   follow-up questions.
5. The query plan and pandas result table are shown in the chat for review.

All prompts are stored under [`prompts/`](prompts/). Model:
`openai/gpt-oss-120b` through the Groq API.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env`, or configure it in Streamlit secrets, then run:

```powershell
streamlit run app.py
```

Never commit `.env` or `.streamlit/secrets.toml`. For Streamlit Community
Cloud, add `GROQ_API_KEY` in the app's **Settings > Secrets**.

## Testing

Run the authored tests when ready:

```powershell
python -m unittest discover -s tests -v
```

Tests were intentionally **not run** for this delivery. See
[`test-log.md`](test-log.md) for all test inputs, pending pass/fail status, the
prompt change, and the five-answer spreadsheet cross-check checklist. The
prompt improvement has not been measured; it is unknown whether it helped.

## Responsible AI checks

- Never upload real personal or confidential data.
- Extra CSV fields are removed before display or analysis; raw transaction rows
  are not included in LLM prompts.
- Only validated JSON plans are accepted. Plans use an allowlist and strict
  result limits; raw model output is never run as code.
- Pandas is the source of truth for all calculations.
- Missing columns, unsupported questions, empty results, API failures, and
  invalid model output are surfaced as unavailable or error messages instead of
  invented answers.
- Inspect the displayed query plan and result table before relying on an answer.

## Submission links

- GitHub repository: **Not created**; this workspace has no GitHub remote.
- Live Streamlit app: **Not deployed**. Deployment requires publishing the
  project to a GitHub repository and adding the Groq key to Streamlit Community
  Cloud secrets.
