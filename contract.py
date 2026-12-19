"""Part E1: Single-source-of-truth extraction contract, prompt builder, strict parser, and checker."""
import json

CONTRACT = {
    "reasoning": {"type": "str", "nullable": False, "rule": "string (one sentence)"},
    "customer_name": {"type": "str", "nullable": True, "rule": "string or null"},
    "product": {"type": "str", "nullable": True, "rule": "string or null"},
    "issue_type": {
        "type": "enum",
        "nullable": False,
        "allowed": ["billing", "technical", "cancellation", "other"],
        "rule": "one of billing, technical, cancellation, other",
    },
    "urgency": {
        "type": "enum",
        "nullable": False,
        "allowed": ["urgent", "normal", "low"],
        "rule": "one of urgent, normal, low",
    },
    "refund_requested": {"type": "bool", "nullable": False, "rule": "boolean"},
    "amount_inr": {"type": "number", "nullable": True, "rule": "number or null"},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    schema_desc = {
        k: (f"one of {v['allowed']}" if v["type"] == "enum" else v["rule"])
        for k, v in CONTRACT.items()
    }
    lines = [
        "Write only valid JSON following this contract",
        json.dumps(schema_desc),
    ]
    if feedback:
        lines.append(feedback)
    lines.append(f"MESSAGE: {text}")
    return "\n".join(lines)


def parse(raw):
    try:
        obj = json.loads(raw)
    except Exception as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("JSON root must be an object")
    return obj


def check(result):
    problems = []
    if not isinstance(result, dict):
        return ["result is not a dict"]

    for key, spec in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key: {key}")
            continue
        val = result[key]
        if val is None:
            if not spec["nullable"]:
                problems.append(f"{key} cannot be null")
            continue

        t = spec["type"]
        if t == "str":
            if not isinstance(val, str):
                problems.append(f"{key} must be a string")
        elif t == "bool":
            if not isinstance(val, bool):
                problems.append(f"{key} must be a boolean")
        elif t == "number":
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                problems.append(f"{key} must be a number")
        elif t == "enum":
            if not isinstance(val, str) or val not in spec["allowed"]:
                problems.append(f"{key} must be one of {spec['allowed']}")
    return problems
