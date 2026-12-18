SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING = {"", "NA", "null", "None"}


def safe_int(v):
    try:
        s = str(v).strip()
        if "." in s:
            f = float(s)
            return int(f) if f.is_integer() else None
        return int(s)
    except (ValueError, TypeError):
        return None


def safe_float(v):
    try:
        return float(str(v).strip())
    except (ValueError, TypeError):
        return None


def validate_record(record, schema=SCHEMA):
    issues = []
    for field, rule in schema.items():
        raw = record.get(field, "")
        val = "" if raw is None else str(raw).strip()
        if val in MISSING:
            if rule.get("required"):
                issues.append((field, "required"))
            continue

        t = rule["type"]
        if t == "int":
            parsed = safe_int(val)
            if parsed is None:
                issues.append((field, "type"))
                continue
        elif t == "float":
            parsed = safe_float(val)
            if parsed is None:
                issues.append((field, "type"))
                continue
        else:
            parsed = val

        if "min" in rule and parsed < rule["min"]:
            issues.append((field, "min"))
        if "max" in rule and parsed > rule["max"]:
            issues.append((field, "max"))
        if "allowed" in rule and parsed not in rule["allowed"]:
            issues.append((field, "allowed"))
    return issues
