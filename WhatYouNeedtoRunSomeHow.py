"""
ELEC 872 Week 12 - Agentic AI: Reflection on Chart Generation.

Workflow:  V1 code (LLM) -> run -> chart_v1.png -> reflect (multimodal LLM sees image + code)
           -> V2 code -> run -> chart_v2.png

Run it (free, local models through Ollama):
    python WhatYouNeedtoRunSomeHow.py
    python WhatYouNeedtoRunSomeHow.py --gen ollama/qwen2.5-coder:7b --reflect ollama/gemma3:4b --prompts improved

Changes from the handout version:
  * The module-level demo calls (hard-wired to the paid gpt-4o-mini / gpt-5-mini) were removed;
    the same steps run through run_workflow() from the command line instead.
  * Models are free Ollama models by default (see utils.py for the provider routing).
  * Prompts live in constants with an "original" and an "improved" variant so they can be compared.
  * Each run writes into its own folder: chart_v1.png, chart_v2.png, run_log.html, result.json.
"""
# Standard library imports
import re
import json
import argparse
from pathlib import Path

# Local helper module
import utils


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
SCHEMA_TEXT = """
    - date   (datetime64 — already parsed; use df['date'].dt.year, df['date'].dt.month, etc.)
    - time   (string, HH:MM — do NOT concatenate or combine with the date column)
    - cash_type (string: 'card' or 'cash')
    - card (string)
    - price (number)
    - coffee_name (string)
    - quarter (int, 1–4 — already computed, use directly)
    - month  (int, 1–12 — already computed, use directly)
    - year   (int, e.g. 2024 — already computed, use directly)"""

# Extra guidance added in the "improved" prompt variant (prompt-engineering experiment).
IMPROVED_GENERATION_GUIDANCE = """
    Design guidance (think about it before writing code):
    - First decide WHAT to aggregate. "Sales" means revenue = sum of 'price'; also consider the
      number of transactions. State the metric and the currency/unit in the axis label.
    - For comparing two periods across categories, prefer grouped (side-by-side) bars
      with one colour per period and a legend, sorted by value.
    - Use a colour-blind-friendly pair of colours (e.g. '#1f77b4' and '#ff7f0e').
    - Rotate long category labels so they do not overlap, and use fig.tight_layout().
    - The title should state the finding, e.g. which year sold more in Q1 and by how much."""

IMPROVED_REFLECTION_CHECKLIST = """
    Critique the chart with this checklist and mention every failed item in the feedback:
    1. Does the chart actually answer the instruction (right filter, right periods, right metric)?
    2. Is the aggregation correct (revenue = sum of price, not a raw scatter of transactions)?
    3. Is the chart type the best one for the comparison?
    4. Are the title, axis labels (with units) and legend clear and complete?
    5. Are labels readable (no overlaps, sensible rotation, sorted categories)?
    6. Are colours distinct and colour-blind friendly?
    7. Is there clutter that can be removed, or a key number (totals, % change) worth annotating?
    Then fix ALL the issues you found in the refined code."""


def generate_chart_code(instruction: str, model: str, out_path_v1: str, prompt_variant: str = "original") -> str:
    """Generate Python code to make a plot with matplotlib using tag-based wrapping."""

    extra = IMPROVED_GENERATION_GUIDANCE if prompt_variant == "improved" else ""

    prompt = f"""
    You are a data visualization expert.

    Return your answer *strictly* in this format:

    <execute_python>
    # valid python code here
    </execute_python>

    Do not add explanations, only the tags and the code.

    The code should create a visualization from a DataFrame 'df' with these columns:{SCHEMA_TEXT}

    User instruction: {instruction}
    {extra}

    Requirements for the code:
    1. Assume the DataFrame is already loaded as 'df'. Do NOT read any file and do NOT reassign df.
    2. Use matplotlib for plotting.
    3. Add clear title, axis labels, and legend if needed.
    4. Save the figure as '{out_path_v1}' with dpi=300.
    5. Do not call plt.show().
    6. Close all plots with plt.close().
    7. Add all necessary import python statements
    8. CRITICAL: 'date' is datetime64 — never use string concatenation on it.
       Filter by year/quarter using the 'year' and 'quarter' integer columns.
    9. Do NOT use ax.bar_label / plt.bar_label. If you want value labels, use ax.text with f-strings.
    10. Only use plain format strings such as f"{{v:,.0f}}" (no spaces inside the format specifier).
    11. Stick to basic, widely supported matplotlib functions (bar, plot, legend, title, xlabel, ylabel, tight_layout, savefig).

    Return ONLY the code wrapped in <execute_python> tags.
    """

    response = utils.get_response(model, prompt)
    return response


def reflect_on_image_and_regenerate(
    chart_path: str,
    instruction: str,
    model_name: str,
    out_path_v2: str,
    code_v1: str,
    prompt_variant: str = "original",
) -> tuple[str, str]:
    """
    Critique the chart IMAGE and the original code against the instruction,
    then return refined matplotlib code.
    Returns (feedback, refined_code_with_tags).
    Supports OpenAI, Anthropic (Claude) and the free OpenAI-compatible providers (Ollama, Groq, ...).
    """
    media_type, b64 = utils.encode_image_b64(chart_path)

    checklist = IMPROVED_REFLECTION_CHECKLIST if prompt_variant == "improved" else ""

    prompt = f"""
    You are a data visualization expert.
    Your task: critique the attached chart and the original code against the given instruction,
    then return improved matplotlib code.
    {checklist}

    Original code (for context):
    {code_v1}

    OUTPUT FORMAT (STRICT):
    1) First line: a valid JSON object with ONLY the "feedback" field.
    Example: {{"feedback": "The legend is unclear and the axis labels overlap."}}

    2) After a newline, output ONLY the refined Python code wrapped in:
    <execute_python>
    ...
    </execute_python>

    3) Import all necessary libraries in the code. Don't assume any imports from the original code.

    HARD CONSTRAINTS:
    - Do NOT include Markdown, backticks, or any extra prose outside the two parts above.
    - Use pandas/matplotlib only (no seaborn).
    - Assume df already exists; do not read from files.
    - Save to '{out_path_v2}' with dpi=300.
    - Always call plt.close() at the end (no plt.show()).
    - Include all necessary import statements.
    - Do NOT use ax.bar_label / plt.bar_label. If you want value labels, use ax.text with f-strings.
    - Only use plain format strings such as f"{{v:,.0f}}" (no spaces inside the format specifier).
    - Stick to basic, widely supported matplotlib functions.

    IMPORTANT: The 'date' column is already a pandas datetime64 type.
    - Do NOT concatenate 'date' with 'time' using string operations.
    - To filter by year/quarter, use: df[df['year'] == 2024] or df['date'].dt.year == 2024
    - The 'quarter' and 'year' columns already exist as integers; use them directly.

    Schema (columns available in df):{SCHEMA_TEXT}

    CRITICAL TYPE RULE: 'date' is already datetime64.
    - NEVER do: df['date'] + ' ' + df['time']  ← this will crash
    - ALWAYS filter by year/quarter using the integer columns: df[df['year'] == 2024]

    Instruction:
    {instruction}
    """

    # In case the name is "Claude" or "Anthropic", use the safe helper
    lower = model_name.lower()
    if "claude" in lower or "anthropic" in lower:
        content = utils.image_anthropic_call(model_name, prompt, media_type, b64)
    else:
        # OpenAI + every OpenAI-compatible free provider (routing happens inside utils)
        content = utils.image_openai_call(model_name, prompt, media_type, b64)

    # CHANGED: keep the raw reply in the log so parsing problems can be diagnosed
    utils.print_html(content, title=f"Raw reflection response ({model_name})")

    # --- Parse ONLY the first JSON line (feedback) ---
    lines = content.strip().splitlines()
    json_line = lines[0].strip() if lines else ""

    try:
        obj = json.loads(json_line)
    except Exception as e:
        # Fallback: try to capture the first {...} in all the content
        m_json = re.search(r"\{.*?\}", content, flags=re.DOTALL)
        if m_json:
            try:
                obj = json.loads(m_json.group(0))
            except Exception as e2:
                obj = {"feedback": f"Failed to parse JSON: {e2}", "refined_code": ""}
        else:
            obj = {"feedback": f"Failed to find JSON: {e}", "refined_code": ""}

    # --- Extract refined code from <execute_python>...</execute_python> ---
    # CHANGED: small local models sometimes echo an empty example block or use ```python fences,
    # so take the longest non-empty <execute_python> block, falling back to fenced code.
    blocks = [b.strip() for b in re.findall(r"<execute_python>([\s\S]*?)</execute_python>", content)]
    blocks += [b.strip() for b in re.findall(r"```(?:python)?\s*([\s\S]*?)```", content)
               if "plt." in b and "<execute_python>" not in b]
    blocks = [b for b in blocks if b and b != "..."]
    if not blocks:
        # Last resort: everything after the feedback JSON, with fences / tag words removed
        tail = content[content.find("}") + 1:] if "}" in content else content
        tail = re.sub(r"</?execute_python>|```[a-z_]*|^\s*execute_python\s*$", "", tail, flags=re.M).strip()
        if "plt." in tail:
            blocks = [tail]
    refined_code_body = max(blocks, key=len) if blocks else ""
    refined_code = utils.ensure_execute_python_tags(refined_code_body)

    feedback = str(obj.get("feedback", "")).strip()
    return feedback, refined_code


def run_workflow(
    dataset_path: str,
    user_instructions: str,
    generation_model: str,
    reflection_model: str,
    image_basename: str = "chart",
    prompt_variant: str = "original",
):
    """
    End-to-end pipeline:
      1) load dataset
      2) generate V1 code
      3) execute V1 → produce chart_v1.png
      4) reflect on V1 (image + original code) → feedback + refined code
      5) execute V2 → produce chart_v2.png

    Returns a dict with all artifacts (codes, feedback, image paths).
    """
    # 0) Load dataset; utils handles parsing and feature derivations (e.g., year/quarter)
    df = utils.load_and_prepare_data(dataset_path)
    utils.print_html(df.sample(n=5), title="Random Sample of Dataset")

    # Paths to store charts
    out_v1 = f"{image_basename}_v1.png"
    out_v2 = f"{image_basename}_v2.png"

    # 1) Generate code (V1)
    utils.print_html("Step 1: Generating chart code (V1)… 📈")
    code_v1 = generate_chart_code(
        instruction=user_instructions,
        model=generation_model,
        out_path_v1=out_v1,
        prompt_variant=prompt_variant,
    )
    utils.print_html(code_v1, title="LLM output with first draft code (V1)")

    # 2) Execute V1 (hard-coded: extract <execute_python> block and run immediately)
    utils.print_html("Step 2: Executing chart code (V1)… 💻")
    match = re.search(r"<execute_python>([\s\S]*?)</execute_python>", code_v1)
    # CHANGED: small local models sometimes forget the tags; run_generated_code also accepts raw code
    initial_code = match.group(1).strip() if match else code_v1
    utils.run_generated_code(initial_code, df, model=generation_model)
    if not Path(out_v1).exists():
        raise SystemExit(f"V1 chart was not produced ({out_v1}); see the errors above.")
    utils.print_html(out_v1, is_image=True, title="Generated Chart (V1)")

    # 3) Reflect on V1 (image + original code) to get feedback and refined code (V2)
    utils.print_html("Step 3: Reflecting on V1 (image + code) and generating improvements… 🔁")
    feedback, code_v2 = reflect_on_image_and_regenerate(
        chart_path=out_v1,
        instruction=user_instructions,
        model_name=reflection_model,
        out_path_v2=out_v2,
        code_v1=code_v1,  # pass original code for context
        prompt_variant=prompt_variant,
    )
    utils.print_html(feedback, title="Reflection feedback on V1")
    utils.print_html(code_v2, title="LLM output with revised code (V2)")

    # 4) Execute V2 (hard-coded: extract <execute_python> block and run immediately)
    utils.print_html("Step 4: Executing refined chart code (V2)… 🖼️")
    match = re.search(r"<execute_python>([\s\S]*?)</execute_python>", code_v2)
    if match:
        reflected_code = match.group(1).strip()
        utils.run_generated_code(reflected_code, df, model=reflection_model)
    if Path(out_v2).exists():
        utils.print_html(out_v2, is_image=True, title="Regenerated Chart (V2)")
    else:
        utils.print_html(f"V2 chart was not produced ({out_v2}).", title="❌ V2 failed")

    return {
        "code_v1": code_v1,
        "chart_v1": out_v1,
        "feedback": feedback,
        "code_v2": code_v2,
        "chart_v2": out_v2,
    }


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Reflection-pattern chart generation workflow")
    parser.add_argument("--gen", default="ollama/qwen2.5-coder:7b", help="model that writes V1 code")
    parser.add_argument("--reflect", default="ollama/qwen2.5vl:7b", help="multimodal model that critiques V1")
    parser.add_argument("--prompts", choices=["original", "improved"], default="original")
    parser.add_argument("--instruction",
                        default="Create a plot comparing Q1 coffee sales in 2024 and 2025 using the data in coffee_sales.csv.")
    parser.add_argument("--out", default=None, help="output folder (default: runs/<models>_<prompts>)")
    args = parser.parse_args()

    tag = f"{args.gen.split('/')[-1]}__{args.reflect.split('/')[-1]}__{args.prompts}".replace(":", "-")
    out_dir = Path(args.out) if args.out else here / "runs" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    utils.HTML_LOG_PATH = str(out_dir / "run_log.html")

    result = run_workflow(
        dataset_path=str(here / "coffee_sales.csv"),
        user_instructions=args.instruction,
        generation_model=args.gen,
        reflection_model=args.reflect,
        image_basename=str(out_dir / "chart"),
        prompt_variant=args.prompts,
    )
    (out_dir / "result.json").write_text(json.dumps(
        {**result, "generation_model": args.gen, "reflection_model": args.reflect,
         "prompt_variant": args.prompts, "instruction": args.instruction}, indent=2))
    print(f"\nDone. Open {out_dir/'run_log.html'} to see the whole run.")
