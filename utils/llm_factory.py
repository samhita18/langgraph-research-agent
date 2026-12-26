"""One place to create the language model and to read JSON from its replies."""
import json
import os
import re

# default models; override with LLM_MODEL in .env
MODELS = {"groq": "openai/gpt-oss-120b", "openai": "gpt-4o-mini", "gemini": "gemini-2.5-flash"}
KEYS = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GOOGLE_API_KEY"}


def get_llm(provider: str = "groq", temperature: float = 0.2):
    if provider not in MODELS:
        raise ValueError(f"Unknown provider '{provider}'. Use one of {list(MODELS)}.")
    key = os.getenv(KEYS[provider])
    if not key:
        raise EnvironmentError(f"{KEYS[provider]} is not set. Copy .env.example to .env and add it.")
    model = os.getenv("LLM_MODEL") or MODELS[provider]
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=model, temperature=temperature, api_key=key, max_retries=6)
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=temperature, api_key=key, max_retries=6)
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=model, temperature=temperature, google_api_key=key, max_retries=6)


def text_of(message) -> str:
    """Some providers return a list of parts instead of a string."""
    c = message.content
    return (c if isinstance(c, str) else "".join(p if isinstance(p, str) else p.get("text", "") for p in c)).strip()


def ask_json(chain, values: dict, check, attempts: int = 2):
    """Ask until the reply is JSON that passes `check`. Returns None if it never does; callers must handle that."""
    for _ in range(attempts):
        found = re.search(r"[\[{].*[\]}]", text_of(chain.invoke(values)), re.DOTALL)
        try:
            data = json.loads(found[0]) if found else None
            if data is not None and check(data):
                return data
        except json.JSONDecodeError:
            pass
    return None
