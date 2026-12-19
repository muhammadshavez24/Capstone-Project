"""Part A Schema Validation: non-normalising record validator against SCHEMA."""
import csv
import math
from collections import Counter

MISSING_TOKENS = {"", "NA", "null", "None"}

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


def is_missing(val):
    """Return True if val is None or a missing placeholder after trimming."""
    if val is None:
        return True
    return str(val).strip() in MISSING_TOKENS


def safe_int(val):
    """Parse val as int without raising; returns (ok, int_value)."""
    try:
        return True, int(str(val).strip())
    except (ValueError, TypeError):
        return False, None


def safe_float(val):
    """Parse val as finite float without raising; returns (ok, float_value)."""
    try:
        x = float(str(val).strip())
        if not math.isfinite(x):
            return False, None
        return True, x
    except (ValueError, TypeError):
        return False, None


def validate_record(record, schema=SCHEMA):
    """Validate a single record dict against schema without normalising values.
    Returns a list of (field, rule) violation tuples."""
    violations = []
    for field, rules in schema.items():
        raw_val = record.get(field)
        if is_missing(raw_val):
            if rules.get("required"):
                violations.append((field, "required"))
            continue

        expected_type = rules.get("type")
        parsed_val = raw_val
        if expected_type == "int":
            ok, parsed_val = safe_int(raw_val)
            if not ok:
                violations.append((field, "type"))
                continue
        elif expected_type == "float":
            ok, parsed_val = safe_float(raw_val)
            if not ok:
                violations.append((field, "type"))
                continue
        else:
            parsed_val = str(raw_val)

        if "min" in rules and parsed_val < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and parsed_val > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and parsed_val not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def evaluate_stage(records, stage, schema=SCHEMA):
    """Return (pair_counts, rows_with_any_violation) for a list of record dicts."""
    pair_counts = Counter()
    rows_with_any = 0
    for rec in records:
        errs = validate_record(rec, schema)
        if errs:
            rows_with_any += 1
            for pair in errs:
                pair_counts[pair] += 1
    rows = [
        (stage, field, rule, count)
        for (field, rule), count in sorted(pair_counts.items())
    ]
    rows.append((stage, "ALL", "rows_with_any_violation", rows_with_any))
    return rows


def write_validation_report(raw_records, clean_records, out_path="outputs/validation_report.csv"):
    """Validate raw and clean subscriber records and write outputs/validation_report.csv."""
    report_rows = evaluate_stage(raw_records, "raw") + evaluate_stage(clean_records, "clean")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "field", "rule", "violations"])
        writer.writerows(report_rows)
    return report_rows
