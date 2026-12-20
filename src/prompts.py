import re
from typing import Dict, List

SYSTEM_PROMPT = (
    "You are an expert SQLite database engineer. "
    "Given a database schema, a user question, and optional domain hints, "
    "write a single valid SQLite query that accurately answers the question. "
    "Return ONLY the SQL query inside a ```sql ... ``` code block."
)


def build_messages(schema: str, question: str, evidence: str = "") -> List[Dict[str, str]]:
    """Build chat messages combining the DB schema, hint, and question."""
    user_parts = [f"### Database Schema:\n{schema}"]
    if evidence and evidence.strip():
        user_parts.append(f"### Hint:\n{evidence.strip()}")
    user_parts.append(f"### Question:\n{question.strip()}")
    user_parts.append("Write the SQLite query inside a ```sql``` code block:")

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def extract_sql(response_text: str) -> str:
    """Pull the SQL query out of the model's text reply."""
    # 1. Best case: model followed instructions and used ```sql ... ```
    matches = re.findall(r"```sql\s*(.*?)```", response_text, flags=re.IGNORECASE | re.DOTALL)
    if matches:
        return matches[-1].strip()

    # 2. Fallback: generic ``` ... ``` code block
    matches = re.findall(r"```\s*(.*?)```", response_text, flags=re.DOTALL)
    if matches:
        return matches[-1].strip()

    # 3. Last resort: return cleaned raw text
    return response_text.strip()