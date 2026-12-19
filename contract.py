"""Part E1 Contract: single dictionary driving both extraction prompt and strict validation."""
import json

CONTRACT = {
    "reasoning": {"type": "str", "nullable": False, "rule": "string (one sentence)"},
    "customer_name": {"type": "str", "nullable": True, "rule": "string or null"},
    "product": {"type": "str", "nullable": True, "rule": "string or null"},
    "issue_type": {
        "type": "str",
        "nullable": False,
        "allowed": ["billing", "technical", "cancellation", "other"],
        "rule": "one of billing, technical, cancellation, other",
    },
    "urgency": {
        "type": "str",
        "nullable": False,
        "allowed": ["urgent", "normal", "low"],
        "rule": "one of urgent, normal, low",
    },
    "refund_requested": {"type": "bool", "nullable": False, "rule": "boolean"},
    "amount_inr": {
        "type": "number",
        "nullable": True,
        "rule": "number or null (a boolean is not a number)",
    },
}


def clean_for_prompt(text):
    """Strip exclamation marks and collapse whitespace."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Build extraction prompt from CONTRACT, placing any feedback above MESSAGE: <text>."""
    contract_spec = {k: v["rule"] for k, v in CONTRACT.items()}
    lines = [
        "Write only valid JSON following this contract",
        json.dumps(contract_spec),
    ]
    if feedback:
        lines.append(feedback)
    lines.append(f"MESSAGE: {text}")
    return "\n".join(lines)


def parse(raw):
    """Strictly parse raw text as a JSON object; never strip fences or repair."""
    try:
        obj = json.loads(raw)
    except Exception as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("JSON root must be an object")
    return obj


def check(result):
    """Validate parsed dict against CONTRACT; return list of problem strings."""
    problems = []
    for key, spec in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key '{key}'")
            continue
        val = result[key]
        if val is None:
            if not spec["nullable"]:
                problems.append(f"'{key}' cannot be null")
            continue

        expected = spec["type"]
        if expected == "str" and not isinstance(val, str):
            problems.append(f"'{key}' must be a string")
            continue
        if expected == "bool" and not isinstance(val, bool):
            problems.append(f"'{key}' must be a boolean")
            continue
        if expected == "number" and (isinstance(val, bool) or not isinstance(val, (int, float))):
            problems.append(f"'{key}' must be a number")
            continue

        if "allowed" in spec and val not in spec["allowed"]:
            problems.append(f"'{key}' value '{val}' not in {spec['allowed']}")
    return problems
