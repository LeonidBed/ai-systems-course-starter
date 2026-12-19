"""TODO: adapt this deliberately simple rule-based baseline to your variant.
Do not use expected answers or any LLM here.
"""
import re

def predict(text: str) -> dict:
    t = text.casefold()
    if any(x in t for x in ("оплат", "платіж", "підписк", "рахун", "списал", "гроші")):
        category = "billing"
    elif any(x in t for x in ("парол", "увійти", "вхід", "акаунт", "авторизац")):
        category = "account_access"
    elif any(x in t for x in ("додайте", "хотілося б", "було б добре", "пропоную")):
        category = "feature_request"
    else:
        category = "technical_bug"
    if any(x in t for x in ("весь сервіс", "усі користувачі", "гроші зникли")):
        priority = "critical"
    elif any(x in t for x in ("неможливо", "не можу", "не працює", "без обходу")):
        priority = "high"
    elif category == "feature_request" or any(x in t for x in ("колір", "іконк", "косметич")):
        priority = "low"
    else:
        priority = "medium"
    error = re.search(r"\b(?:HTTP\s+\d{3}|ERR_[A-Z0-9_]+)\b", text)
    module = re.search(r'(?:модуль|екран)\s+[«"]([^»"]+)[»"]', text, re.I)
    return {
        "category": category, "priority": priority,
        "error_code": error.group(0) if error else None,
        "affected_module": module.group(1) if module else None,
        "summary": ("Звернення: " + " ".join(text.split()))[:250],
    }
