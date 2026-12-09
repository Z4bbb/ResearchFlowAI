"""Make backend error text suitable for the interface. No Streamlit code.

The backend's messages name the AI provider and its environment variables.
That detail helps a developer but not a user, so the interface shows a
neutral version and the original goes to the log.
"""

import logging
import re

LOG = logging.getLogger("researchflow")

# Most specific first. Each rule keeps the sentence grammatical.
_RULES = [
    (r"DEEPSEEK_API_KEY is not set", "The API key is not set"),
    (r"DEEPSEEK_API_KEY", "the API key in your .env file"),
    (r"DEEPSEEK_BASE_URL", "the service address setting"),
    (r"DEEPSEEK_MODEL", "the model setting"),
    (r"\bThe DeepSeek\b", "The AI service"),
    (r"\bthe DeepSeek\b", "the AI service"),
    (r"(^|[.!?]\s+)DeepSeek's", r"\1The AI service's"),
    (r"(^|[.!?]\s+)DeepSeek\b", r"\1The AI service"),
    (r"\bDeepSeek's", "the AI service's"),
    (r"\bDeepSeek\b", "the AI service"),
]


def user_message(text: str) -> str:
    """The text with provider and setting names replaced.

    If anything changed, the original is logged for the developer. Messages
    never contain key values, so nothing secret is logged.
    """
    shown = text
    for pattern, replacement in _RULES:
        shown = re.sub(pattern, replacement, shown)
    if shown != text:
        LOG.warning("Backend message shown to the user as neutral text: %s", text)
    return shown
