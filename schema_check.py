"""Part A Task 4: Schema validation against the verbatim subscriber schema."""
import math
import os
from collections import Counter

import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_TOKENS = {"", "NA", "null", "None"}


def safe_int(val):
    try:
        return int(val), True
    except (ValueError, TypeError):
        return None, False


def safe_float(val):
    try:
        num = float(val)
        if math.isnan(num) or math.isinf(num):
            return None, False
        return num, True
    except (ValueError, TypeError):
        return None, False


def _is_missing(val):
    if val is None:
        return True
    return str(val).strip() in MISSING_TOKENS


def validate_record(record, schema=SCHEMA):
    """Validate one record dict without normalising anything. Returns list of (field, rule) pairs."""
    violations = []
    for field, rules in schema.items():
        val = record.get(field)
        missing = _is_missing(val)
        if rules.get("required") and missing:
            violations.append((field, "required"))
            continue
        if missing:
            continue

        expected_type = rules.get("type", "str")
        if expected_type == "int":
            parsed, ok = safe_int(val)
            if not ok:
                violations.append((field, "type"))
                continue
        elif expected_type == "float":
            parsed, ok = safe_float(val)
            if not ok:
                violations.append((field, "type"))
                continue
        else:
            if not isinstance(val, str):
                violations.append((field, "type"))
                continue
            parsed = val

        if "min" in rules and parsed < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and parsed > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and parsed not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def run_validation_report(
    raw_path="data/raw_subscribers.csv",
    clean_path="data/clean/subscribers.csv",
    output_path="outputs/validation_report.csv",
):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    rows_out = []

    for stage, path in [("raw", raw_path), ("clean", clean_path)]:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        counts = Counter()
        rows_with_any = 0
        for rec in df.to_dict(orient="records"):
            errs = validate_record(rec, SCHEMA)
            if errs:
                rows_with_any += 1
                for field, rule in errs:
                    counts[(field, rule)] += 1
        for (field, rule), n in sorted(counts.items()):
            rows_out.append({"stage": stage, "field": field, "rule": rule, "violations": n})
        rows_out.append({
            "stage": stage,
            "field": "ALL",
            "rule": "rows_with_any_violation",
            "violations": rows_with_any,
        })

    pd.DataFrame(rows_out, columns=["stage", "field", "rule", "violations"]).to_csv(output_path, index=False)


if __name__ == "__main__":
    run_validation_report()
