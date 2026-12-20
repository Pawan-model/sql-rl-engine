from src.prompts import build_messages, extract_sql


def test_extract_sql_fenced():
    reply = "Here is the query:\n```sql\nSELECT COUNT(*) FROM users;\n```"
    assert extract_sql(reply) == "SELECT COUNT(*) FROM users;"


def test_build_messages_includes_hint():
    msgs = build_messages("CREATE TABLE t(a INT);", "Count rows", "a > 0 means active")
    assert len(msgs) == 2
    assert "a > 0 means active" in msgs[1]["content"]