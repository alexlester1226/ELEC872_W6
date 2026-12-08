# === Standard Library ===
import os
import re
import json
import base64
import mimetypes
from pathlib import Path

# === Third-Party ===
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image  # (kept if you need it elsewhere)
from dotenv import load_dotenv
from openai import OpenAI
from html import escape

# === Env & Clients ===
# CHANGED for local/free use: the original file pointed the Anthropic client at a
# DeepLearning.AI-internal proxy (jupyter-api-proxy.internal.dlai) that only exists
# inside their hosted notebooks, and needed paid OpenAI keys. Clients are now created
# lazily, and models are routed by a "provider/" prefix in the model name:
#   ollama/qwen2.5vl:7b        -> local Ollama server (free, no key)
#   groq/llama-3.3-70b-versatile, gemini/gemini-2.0-flash, openrouter/...  -> free tiers (need key in .env)
#   claude-...                 -> Anthropic (needs ANTHROPIC_API_KEY)
#   anything else              -> OpenAI (needs OPENAI_API_KEY)
load_dotenv()

OPENAI_COMPATIBLE_PROVIDERS = {
    # prefix:     (base_url, env var holding the key)
    "ollama":     (os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"), None),
    "groq":       ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "gemini":     ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}

_clients: dict = {}


def _split_model(model: str) -> tuple[str, str]:
    """'ollama/qwen2.5vl:7b' -> ('ollama', 'qwen2.5vl:7b'); 'gpt-4o-mini' -> ('openai', 'gpt-4o-mini')."""
    prefix, _, rest = model.partition("/")
    if rest and prefix.lower() in OPENAI_COMPATIBLE_PROVIDERS:
        return prefix.lower(), rest
    if "claude" in model.lower() or "anthropic" in model.lower():
        return "anthropic", model
    return "openai", model


def _client(provider: str):
    """Create (once) and return the API client for a provider."""
    if provider not in _clients:
        if provider == "anthropic":
                        _clients[provider] = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        elif provider == "openai":
            _clients[provider] = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        else:
            base_url, key_env = OPENAI_COMPATIBLE_PROVIDERS[provider]
            key = os.getenv(key_env) if key_env else "ollama"  # Ollama ignores the key
            if not key:
                raise RuntimeError(f"Set {key_env} in your .env file to use {provider}/ models.")
            _clients[provider] = OpenAI(base_url=base_url, api_key=key)
    return _clients[provider]


def _strip_thinking(text: str) -> str:
    """Some free reasoning models (deepseek-r1, qwen3) prepend <think>...</think>; drop it."""
    return re.sub(r"<think>[\s\S]*?</think>", "", text or "").strip()


def get_response(model: str, prompt: str) -> str:
    """Send a text-only prompt to the chosen model and return its text reply."""
    provider, name = _split_model(model)
    if provider == "anthropic":
        message = _client(provider).messages.create(
            model=name,
            max_tokens=2000,
            messages=[{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        )
        return message.content[0].text
    if provider == "openai":
        # OpenAI's Responses API (gpt-4o-mini, gpt-5-mini, o3-mini, ...)
        response = _client(provider).responses.create(model=name, input=prompt)
        return response.output_text
    # Free providers (Ollama, Groq, Gemini, OpenRouter) speak the Chat Completions API
    resp = _client(provider).chat.completions.create(
        model=name,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return _strip_thinking(resp.choices[0].message.content)


# === Data Loading ===
def load_and_prepare_data(csv_path: str) -> pd.DataFrame:
    """Load CSV and derive date parts commonly used in charts."""
    df = pd.read_csv(csv_path)
    # Be tolerant if 'date' exists
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["quarter"] = df["date"].dt.quarter
        df["month"] = df["date"].dt.month
        df["year"] = df["date"].dt.year
    return df

# === Helpers ===
def make_schema_text(df: pd.DataFrame) -> str:
    """Return a human-readable schema from a DataFrame."""
    return "\n".join(f"- {c}: {dt}" for c, dt in df.dtypes.items())

def ensure_execute_python_tags(text: str) -> str:
    """Normalize code to be wrapped in <execute_python>...</execute_python>."""
    text = text.strip()
    # Strip ```python fences if present
    text = re.sub(r"^```(?:python)?\s*|\s*```$", "", text).strip()
    if "<execute_python>" not in text:
        text = f"<execute_python>\n{text}\n</execute_python>"
    return text

def encode_image_b64(path: str) -> tuple[str, str]:
    """Return (media_type, base64_str) for an image file path."""
    mime, _ = mimetypes.guess_type(path)
    media_type = mime or "image/png"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return media_type, b64


import base64
from IPython.display import HTML, display
import pandas as pd
from typing import Any

def print_html(content: Any, title: str | None = None, is_image: bool = False):
    """
    Pretty-print inside a styled card.
    - If is_image=True and content is a string: treat as image path/URL and render <img>.
    - If content is a pandas DataFrame/Series: render as an HTML table.
    - Otherwise (strings/others): show as code/text in <pre><code>.
    """
    try:
        from html import escape as _escape
    except ImportError:
        _escape = lambda x: x

    def image_to_base64(image_path: str) -> str:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode("utf-8")

    # Render content
    if is_image and isinstance(content, str):
        b64 = image_to_base64(content)
        rendered = f'<img src="data:image/png;base64,{b64}" alt="Image" style="max-width:100%; height:auto; border-radius:8px;">'
    elif isinstance(content, pd.DataFrame):
        rendered = content.to_html(classes="pretty-table", index=False, border=0, escape=False)
    elif isinstance(content, pd.Series):
        rendered = content.to_frame().to_html(classes="pretty-table", border=0, escape=False)
    elif isinstance(content, str):
        rendered = f"<pre><code>{_escape(content)}</code></pre>"
    else:
        rendered = f"<pre><code>{_escape(str(content))}</code></pre>"

    css = """
    <style>
    .pretty-card{
      font-family: ui-sans-serif, system-ui;
      border: 2px solid transparent;
      border-radius: 14px;
      padding: 14px 16px;
      margin: 10px 0;
      background: linear-gradient(#fff, #fff) padding-box,
                  linear-gradient(135deg, #3b82f6, #9333ea) border-box;
      color: #111;
      box-shadow: 0 4px 12px rgba(0,0,0,.08);
    }
    .pretty-title{
      font-weight:700;
      margin-bottom:8px;
      font-size:14px;
      color:#111;
    }
    /* 🔒 Only affects INSIDE the card */
    .pretty-card pre, 
    .pretty-card code {
      background: #f3f4f6;
      color: #111;
      padding: 8px;
      border-radius: 8px;
      display: block;
      overflow-x: auto;
      font-size: 13px;
      white-space: pre-wrap;
    }
    .pretty-card img { max-width: 100%; height: auto; border-radius: 8px; }
    .pretty-card table.pretty-table {
      border-collapse: collapse;
      width: 100%;
      font-size: 13px;
      color: #111;
    }
    .pretty-card table.pretty-table th, 
    .pretty-card table.pretty-table td {
      border: 1px solid #e5e7eb;
      padding: 6px 8px;
      text-align: left;
    }
    .pretty-card table.pretty-table th { background: #f9fafb; font-weight: 600; }
    </style>
    """

    title_html = f'<div class="pretty-title">{title}</div>' if title else ""
    card = f'<div class="pretty-card">{title_html}{rendered}</div>'

    # CHANGED: the original only worked inside Jupyter. When run as a plain script we
    # print to the terminal and append every card to an HTML log you can open in a browser.
    if _in_notebook():
        display(HTML(css + card))
        return
    print(f"\n=== {title or ''} ===")
    if is_image:
        print(f"[image] {content}")
    else:
        print(content if not isinstance(content, (pd.DataFrame, pd.Series)) else content.to_string())
    global _html_log_started
    mode = "a" if _html_log_started else "w"
    with open(HTML_LOG_PATH, mode, encoding="utf-8") as f:
        if not _html_log_started:
            f.write("<html><head><meta charset='utf-8'>" + css + "</head><body style='max-width:1000px;margin:auto'>")
        f.write(card + "\n")
    _html_log_started = True


HTML_LOG_PATH = "run_log.html"   # set by the script per run
_html_log_started = False


def _in_notebook() -> bool:
    try:
        from IPython import get_ipython
        return get_ipython() is not None and "IPKernelApp" in get_ipython().config
    except Exception:
        return False

    

    
def image_anthropic_call(model_name: str, prompt: str, media_type: str, b64: str) -> str:
    """
    Call Anthropic Claude (messages.create) with text+image and return *all* text blocks concatenated.
    Adds a system message to enforce strict JSON output.
    """
    msg = _client("anthropic").messages.create(
        model=_split_model(model_name)[1],
        max_tokens=2000,
        temperature=0,
        system=(
            "You are a careful assistant. Respond with a single valid JSON object only. "
            "Do not include markdown, code fences, or commentary outside JSON."
        ),
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}},
            ],
        }],
    )

    # Anthropic returns a list of content blocks; collect all text
    parts = []
    for block in (msg.content or []):
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "".join(parts).strip()


def image_openai_call(model_name: str, prompt: str, media_type: str, b64: str) -> str:
    """Text + image prompt for OpenAI and every OpenAI-compatible free provider."""
    data_url = f"data:{media_type};base64,{b64}"
    provider, name = _split_model(model_name)
    if provider == "openai":
        resp = _client(provider).responses.create(
            model=name,
            input=[{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": data_url},
                ],
            }],
        )
        return (resp.output_text or "").strip()
    # Chat Completions vision format (Ollama qwen2.5vl / gemma3 / llama3.2-vision, Groq, Gemini, ...)
    resp = _client(provider).chat.completions.create(
        model=name,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }],
        temperature=0.2,
    )
    return _strip_thinking(resp.choices[0].message.content)


# === Safe execution of LLM-generated code ===
import traceback as _traceback


def extract_code(text: str) -> str:
    """Return the code inside <execute_python>...</execute_python> (or the raw text if no tags)."""
    m = re.search(r"<execute_python>([\s\S]*?)</execute_python>", text)
    code = m.group(1) if m else text
    code = re.sub(r"^```(?:python)?\s*|\s*```$", "", code.strip()).strip()
    # CHANGED: small models sometimes leave a stray 'execute_python' / 'python' line at the top
    code = re.sub(r"^(?:execute_python|python)\s*\n", "", code).strip()
    return code


def run_generated_code(code: str, df: pd.DataFrame, model: str = "gpt-4o-mini", max_retries: int = 2) -> str:
    """
    Execute LLM-generated plotting code with a fresh namespace containing `df`.
    If it raises, send the code + traceback back to the model, ask for a corrected
    version and retry (at most `max_retries` times). Returns the code that finally ran.
    Never raises: on repeated failure it prints the error and returns the last code.
    """
    code = extract_code(code)
    for attempt in range(max_retries + 1):
        try:
            exec(code, {"df": df})
            return code
        except Exception:
            tb = _traceback.format_exc()
            if attempt == max_retries:
                print_html(tb, title="❌ Generated code failed after retries")
                return code
            print_html(tb, title=f"⚠️ Generated code failed (attempt {attempt + 1}); asking the model to fix it")
            fix_prompt = f"""
The following Python/matplotlib code raised an error when executed.
Fix the code so it runs without errors and produces the same chart.

Rules:
- Keep the same intent, title, labels and output path.
- Do NOT use ax.bar_label / plt.bar_label; if value labels are needed use ax.text with f-strings.
- Only use plain format strings like f"{{v:,.0f}}" (no spaces inside format specifiers).
- Use pandas/matplotlib only. Assume df already exists. Do not call plt.show(); call plt.close() at the end.
- Return ONLY the corrected code wrapped in <execute_python></execute_python> tags, no prose.

Error:
{tb}

Code:
{code}
"""
            code = extract_code(get_response(model, fix_prompt))
