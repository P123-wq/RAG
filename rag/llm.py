import os

import httpx
from dotenv import load_dotenv
from google import genai
from openai import OpenAI

load_dotenv()


def answer_with_context(
    question: str,
    context_blocks: list[str],
) -> tuple[str, str]:
    """
    Returns (answer, mode_label).
    mode_label: 'gemini' | 'openai' | 'ollama' | 'context_only'
    """
    context = "\n\n---\n\n".join(context_blocks)
    system = (
        "You are a helpful assistant for an internal demo. Answer ONLY using the "
        "context below. If the context is insufficient, say what is missing. "
        "Be concise and professional."
    )
    user = f"Context:\n{context}\n\nQuestion: {question}"

    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        gmodel = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
        try:
            client = genai.Client(api_key=gemini_key)
            r = client.models.generate_content(
                model=gmodel,
                contents=f"{system}\n\n{user}",
            )
            text = (getattr(r, "text", None) or "").strip()
            if text:
                return text, "gemini"
        except Exception:
            pass

    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        client = OpenAI(api_key=api_key)
        r = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
        )
        text = r.choices[0].message.content or ""
        return text.strip(), "openai"

    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    omodel = os.getenv("OLLAMA_MODEL", "llama3.2")
    try:
        with httpx.Client(timeout=120.0) as client:
            r = client.post(
                f"{base}/api/generate",
                json={
                    "model": omodel,
                    "prompt": f"{system}\n\n{user}",
                    "stream": False,
                },
            )
            if r.status_code == 200:
                data = r.json()
                resp = data.get("response", "").strip()
                if resp:
                    return resp, "ollama"
    except Exception:
        pass

    # No LLM: show retrieved context as the "answer" for demo continuity
    preview = "\n\n".join(
        f"[Excerpt {i+1}]\n{block[:1200]}{'…' if len(block) > 1200 else ''}"
        for i, block in enumerate(context_blocks[:3])
    )
    note = (
        "No LLM configured. Showing retrieved excerpts only. "
        "Set GEMINI_API_KEY, OPENAI_API_KEY, or run Ollama for full answers."
    )
    return f"{note}\n\n{preview}", "context_only"
