import json

ALLOWED = {
    "issue_type": ["billing", "technical", "cancellation", "other"],
    "urgency": ["low", "normal", "urgent"],
}

REQUIRED_KEYS = [
    "reasoning",
    "customer_name",
    "product",
    "issue_type",
    "urgency",
    "refund_requested",
    "amount_inr",
]


def build_extract_prompt(ticket_text, retry_error=None):
    issue_opts = ", ".join(ALLOWED["issue_type"])
    urgency_opts = ", ".join(ALLOWED["urgency"])
    base = (
        "Extract ticket details as valid JSON with keys: "
        + ", ".join(REQUIRED_KEYS)
        + f". Allowed issue_type: [{issue_opts}]. Allowed urgency: [{urgency_opts}]. "
        "refund_requested must be boolean. amount_inr must be a number or null. "
        "Return JSON only with no markdown fences."
    )
    if retry_error:
        base += f" Your previous reply was invalid: {retry_error}. Return valid JSON only."
    return base + "\nMESSAGE: " + ticket_text


def check_contract(raw_text):
    try:
        data = json.loads(raw_text)
    except Exception as e:
        return None, "parse", str(e)

    if not isinstance(data, dict):
        return None, "parse", "Expected JSON object"

    for k in REQUIRED_KEYS:
        if k not in data:
            return None, "schema", f"Missing key: {k}"

    if data["issue_type"] not in ALLOWED["issue_type"]:
        return None, "schema", f"Invalid issue_type: {data['issue_type']}"

    if data["urgency"] not in ALLOWED["urgency"]:
        return None, "schema", f"Invalid urgency: {data['urgency']}"

    if not isinstance(data["refund_requested"], bool):
        return None, "schema", "refund_requested must be boolean"

    amt = data["amount_inr"]
    if amt is not None and (isinstance(amt, bool) or not isinstance(amt, (int, float))):
        return None, "schema", f"amount_inr must be number or null, got {type(amt).__name__}"

    return data, None, None
