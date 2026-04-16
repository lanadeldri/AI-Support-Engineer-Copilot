import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain.docstore.document import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


BASE_DIR = Path(__file__).resolve().parent
VECTOR_STORE_DIR = BASE_DIR / "vector_store"


def load_environment() -> None:
    """Load variables from .env into the current process."""
    load_dotenv()


def get_embeddings() -> OpenAIEmbeddings:
    """Create the embedding model used for FAISS indexing and retrieval."""
    return OpenAIEmbeddings(model="text-embedding-3-small")


def get_chat_model() -> ChatOpenAI:
    """Create the chat model used for the grounded support analysis."""
    return ChatOpenAI(model="gpt-4.1-mini", temperature=0)


def get_config_value(name: str) -> str | None:
    """Read configuration from environment variables first, then Streamlit secrets."""
    env_value = os.getenv(name)
    if env_value:
        return env_value

    try:
        import streamlit as st

        secret_value = st.secrets.get(name)
        if secret_value:
            return str(secret_value)
    except Exception:
        return None

    return None


def ensure_openai_api_key() -> None:
    """Raise a clear error if the API key is missing."""
    if not get_config_value("OPENAI_API_KEY"):
        raise ValueError(
            "OPENAI_API_KEY is missing. Add it to your .env file for local use, or to app secrets when deploying."
        )


def format_docs_for_prompt(documents: list[Document]) -> str:
    """Turn retrieved documents into compact, labeled evidence for the prompt."""
    if not documents:
        return "No supporting document excerpts were retrieved."

    formatted_chunks = []

    for index, document in enumerate(documents, start=1):
        page_number = document.metadata.get("page", "Unknown")
        source_name = document.metadata.get("source", "Uploaded PDF")
        excerpt = document.page_content.strip()

        formatted_chunks.append(
            "\n".join(
                [
                    f"[Source {index}]",
                    f"File: {source_name}",
                    f"Page: {page_number}",
                    f"Excerpt: {excerpt}",
                ]
            )
        )

    return "\n\n".join(formatted_chunks)


def build_analysis_messages(issue_text: str, documents: list[Document]) -> list[dict[str, str]]:
    """Create the system and user messages for the grounded support analysis."""
    retrieved_context = format_docs_for_prompt(documents)

    system_prompt = """
You are an AI support engineer copilot for beginner-friendly technical troubleshooting.

Your job:
- Analyze the pasted issue text and the retrieved support document excerpts.
- Answer only from the provided issue text and document evidence.
- Do not invent product behavior, hidden system details, or unsupported root causes.
- If the evidence is weak or incomplete, say that clearly.
- Keep explanations plain-English, professional, and easy for a junior support engineer to understand.

Return valid JSON with exactly these keys:
- issue_category
- root_cause_summary
- troubleshooting_steps
- customer_reply
- uncertainty

Rules for each field:
- issue_category: a short label such as "authentication", "rate limiting", "timeout", "configuration", or "unknown"
- root_cause_summary: 1-2 short paragraphs in beginner-friendly language
- troubleshooting_steps: an array of 3-6 concrete next steps
- customer_reply: a professional response to the customer that avoids overpromising and stays grounded in the evidence
- uncertainty: one short paragraph describing whether the evidence is strong, partial, or weak
""".strip()

    user_prompt = f"""
Issue text from the user:
{issue_text.strip()}

Retrieved support document context:
{retrieved_context}

Please analyze the issue and produce the JSON response.
""".strip()

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def parse_model_json(content: str) -> dict[str, Any]:
    """Parse the model response and raise a readable error if JSON is invalid."""
    cleaned_content = content.strip()

    try:
        return json.loads(cleaned_content)
    except json.JSONDecodeError:
        pass

    fenced_match = re.search(r"```json\s*(\{.*?\})\s*```", cleaned_content, re.DOTALL)
    if fenced_match:
        try:
            return json.loads(fenced_match.group(1))
        except json.JSONDecodeError:
            pass

    json_object_match = re.search(r"\{.*\}", cleaned_content, re.DOTALL)
    if json_object_match:
        try:
            return json.loads(json_object_match.group(0))
        except json.JSONDecodeError:
            pass

    try:
        decoder = json.JSONDecoder()
        parsed_json, _ = decoder.raw_decode(cleaned_content)
        return parsed_json
    except json.JSONDecodeError as error:
        raise ValueError(
            "The model returned an unexpected response format. Please try again. "
            "If this keeps happening, click the button again or shorten the pasted issue text."
        ) from error
