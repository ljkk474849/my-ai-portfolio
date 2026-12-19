from __future__ import annotations

import hashlib
import io
import json
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq, GroqError
from streamlit.errors import StreamlitSecretNotFoundError

from sales_analyst import (
    DataValidationError,
    InvalidPlanError,
    execute_query,
    format_plan_for_prompt,
    parse_query_plan,
    prepare_sales_data,
)

MODEL_NAME = "openai/gpt-oss-120b"
APP_DIR = Path(__file__).resolve().parent
PLANNER_PROMPT = (APP_DIR / "prompts" / "query_planner.txt").read_text(
    encoding="utf-8"
)
ANSWER_PROMPT = (APP_DIR / "prompts" / "answer_writer.txt").read_text(
    encoding="utf-8"
)
DEFAULT_FOLLOW_UPS = [
    "What is revenue by region?",
    "How do monthly sales compare?",
]

st.set_page_config(
    page_title="Sales data analyst",
    page_icon=":material/analytics:",
    layout="wide",
)


def get_api_key() -> str:
    load_dotenv(APP_DIR / ".env")
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
    except StreamlitSecretNotFoundError:
        secret_key = ""
    return str(secret_key or os.getenv("GROQ_API_KEY", "")).strip()


def request_json(client: Groq, system_prompt: str, user_prompt: str) -> str:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )
    if not response.choices or not response.choices[0].message.content:
        raise InvalidPlanError("Groq returned an empty response.")
    return response.choices[0].message.content


def get_explanation(
    client: Groq,
    question: str,
    plan: dict[str, Any],
    result: pd.DataFrame,
    matched_rows: int,
) -> tuple[str, list[str]]:
    context = json.dumps(
        {
            "question": question,
            "query_plan": plan,
            "matched_row_count": matched_rows,
            "result_table": result.to_dict(orient="records"),
        },
        ensure_ascii=True,
    )
    content = request_json(client, ANSWER_PROMPT, context)
    try:
        answer = json.loads(content)
    except json.JSONDecodeError as error:
        raise InvalidPlanError(
            "Groq returned an explanation that was not valid JSON."
        ) from error
    explanation = answer.get("explanation") if isinstance(answer, dict) else None
    sentence_count = (
        len(re.findall(r"[.!?](?:\s|$)", explanation))
        if isinstance(explanation, str)
        else 0
    )
    if (
        not isinstance(answer, dict)
        or set(answer) != {"explanation", "follow_up_questions"}
        or not isinstance(answer["explanation"], str)
        or not answer["explanation"].strip()
        or sentence_count not in {1, 2}
        or any(character.isdigit() for character in answer["explanation"])
        or not isinstance(answer["follow_up_questions"], list)
        or len(answer["follow_up_questions"]) != 2
        or any(
            not isinstance(question_text, str)
            or not question_text.strip()
            or len(question_text) > 180
            for question_text in answer["follow_up_questions"]
        )
    ):
        raise InvalidPlanError(
            "Groq returned an explanation with an invalid shape."
        )
    follow_ups = [item.strip() for item in answer["follow_up_questions"]]
    if follow_ups[0].casefold() == follow_ups[1].casefold():
        raise InvalidPlanError("Groq returned duplicate follow-up questions.")
    return answer["explanation"].strip(), follow_ups


def render_assistant_message(message: dict[str, Any]) -> None:
    with st.chat_message("assistant"):
        st.text(message["content"])
        if message.get("warning"):
            st.warning(message["warning"])
        if message.get("plan") is not None:
            with st.expander("Query plan used"):
                st.json(message["plan"])
        if message.get("table") is not None:
            if message.get("matched_rows") == 0:
                st.info("No records matched this query.")
            st.dataframe(
                message["table"],
                hide_index=True,
                alt="Pandas-computed result for the sales question",
            )
        follow_ups = message.get("follow_ups", [])
        if follow_ups:
            st.text("Suggested follow-up questions")
            for follow_up in follow_ups:
                st.text(f"- {follow_up}")


st.title("Sales data analyst")
st.caption(
    "Ask questions about revenue, units, orders, regions, product categories, and months. "
    "Pandas computes every result; Groq only plans the query and explains the result."
)

uploaded_file = st.file_uploader(
    "Upload a sales CSV",
    type=["csv"],
    help=(
        "Required columns: order_id, order_date, region, product_category, "
        "units, and unit_price. Extra columns are ignored."
    ),
)

if uploaded_file is None:
    sample_path = APP_DIR / "data" / "sales_transactions.csv"
    if not sample_path.is_file():
        st.error("The bundled sample CSV is missing. Upload a valid sales CSV to continue.")
        st.stop()
    file_bytes = sample_path.read_bytes()
    source_label = "Bundled sample"
else:
    file_bytes = uploaded_file.getvalue()
    source_label = uploaded_file.name

try:
    raw_sales = pd.read_csv(io.BytesIO(file_bytes))
    sales = prepare_sales_data(raw_sales)
except (DataValidationError, pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
    st.error(f"Could not use this CSV: {error}")
    st.stop()

signature = hashlib.sha256(file_bytes).hexdigest()
if st.session_state.get("data_signature") != signature:
    st.session_state["data_signature"] = signature
    st.session_state["messages"] = []
messages: list[dict[str, Any]] = st.session_state.setdefault("messages", [])

date_min = sales["order_date"].min().strftime("%Y-%m-%d")
date_max = sales["order_date"].max().strftime("%Y-%m-%d")
st.caption(
    f"{source_label} | {len(sales):,} rows | dates {date_min} to {date_max} | "
    "extra CSV columns are excluded from processing and display"
)

with st.expander("Preview the data", expanded=not messages):
    st.dataframe(
        sales.head(10),
        hide_index=True,
        alt="Preview of the first ten validated sales rows with computed revenue",
    )

for stored_message in messages:
    if stored_message["role"] == "assistant":
        render_assistant_message(stored_message)
    else:
        with st.chat_message("user"):
            st.text(stored_message["content"])

question = st.chat_input("Ask a question about the sales data")
if question:
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.text(question)

    assistant_message: dict[str, Any] = {
        "role": "assistant",
        "content": "",
        "follow_ups": [],
    }
    api_key = get_api_key()
    if not api_key:
        assistant_message["content"] = (
            "I can't analyze the question until GROQ_API_KEY is configured in "
            "Streamlit secrets or a local .env file."
        )
    else:
        client = Groq(api_key=api_key)
        planner_input = format_plan_for_prompt(question, date_min, date_max)
        try:
            plan_response = request_json(client, PLANNER_PROMPT, planner_input)
            plan = parse_query_plan(plan_response)
        except GroqError:
            assistant_message["content"] = (
                "The Groq API request failed. Check the API key, network connection, "
                "and account quota, then try again."
            )
        except InvalidPlanError as error:
            assistant_message["content"] = (
                f"The AI returned an invalid query plan: {error}"
            )
        else:
            assistant_message["plan"] = plan
            if plan["status"] == "unavailable":
                assistant_message["content"] = f"Not available: {plan['reason']}"
                assistant_message["follow_ups"] = DEFAULT_FOLLOW_UPS
            else:
                result, matched_rows = execute_query(sales, plan)
                assistant_message["table"] = result
                assistant_message["matched_rows"] = matched_rows
                if matched_rows == 0:
                    assistant_message["content"] = (
                        "Not available: there are no records matching the requested "
                        "filters in this dataset."
                    )
                    assistant_message["follow_ups"] = DEFAULT_FOLLOW_UPS
                else:
                    try:
                        explanation, follow_ups = get_explanation(
                            client, question, plan, result, matched_rows
                        )
                    except GroqError:
                        assistant_message["content"] = (
                            "The result table was computed in pandas, but the Groq "
                            "explanation request failed."
                        )
                        assistant_message["warning"] = (
                            "The result is available below; AI explanation and "
                            "follow-up suggestions could not be generated."
                        )
                    except InvalidPlanError as error:
                        assistant_message["content"] = (
                            "The result table was computed in pandas, but the AI "
                            "explanation could not be used."
                        )
                        assistant_message["warning"] = str(error)
                    else:
                        assistant_message["content"] = explanation
                        assistant_message["follow_ups"] = follow_ups

    messages.append(assistant_message)
    render_assistant_message(assistant_message)
