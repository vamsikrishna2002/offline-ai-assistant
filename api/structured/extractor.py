import json
import logging
import re
from typing import Type, TypeVar

from pydantic import BaseModel, ValidationError

from api.ollama_client import chat_with_model

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


_SCHEMA_EXAMPLES: dict[str, str] = {}


def register_example(schema: Type[BaseModel], example: str) -> None:
    """Register a plain-English example for a schema class."""
    _SCHEMA_EXAMPLES[schema.__name__] = example


def build_structured_prompt(user_prompt: str, schema: Type[T]) -> str:
    """
    Wrap the user's prompt with strict JSON instructions.
    Uses a concrete filled-in example rather than raw JSON schema,
    which is far more reliable across smaller local models.
    """
    example = _SCHEMA_EXAMPLES.get(schema.__name__, "")
    example_block = f"\nExample output:\n{example}\n" if example else ""
    fields = list(schema.model_fields.keys())
    field_list = ", ".join(f'"{f}"' for f in fields)

    return f"""You are a data extraction assistant. Respond with ONLY a valid JSON object.
No explanation. No markdown. No code fences. Just the raw JSON.

Required fields: {field_list}
{example_block}
Task: {user_prompt}

JSON:"""


def extract_json_from_response(raw: str) -> dict:
    """
    Extract JSON from the model's response even if it added extra text.
    Tries three strategies in order of strictness.
    """
    # Strategy 1: already clean JSON
    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError:
        pass

    # Strategy 2: JSON wrapped in ```json ... ``` or ``` ... ```
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Strategy 3: find any { ... } block in the response
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    # Strategy 4: the model output valid JSON but forgot the closing }
    stripped = raw.strip()
    if stripped.startswith("{") and not stripped.endswith("}"):
        try:
            return json.loads(stripped + "}")
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not extract valid JSON from response: {raw[:200]}")


def build_retry_prompt(user_prompt: str, schema: Type[T], error_detail: str) -> str:
    """
    Build a correction prompt for retry attempts.
    Shows the model exactly what was wrong AND the exact required structure,
    so it fixes only the bad field without changing the JSON shape.
    """
    # Build an annotated structure showing required fields and constrained values
    lines = ["{"]
    for field_name, field_info in schema.model_fields.items():
        args = getattr(field_info.annotation, "__args__", None)
        is_required = field_info.is_required()
        if args and all(isinstance(a, str) for a in args):
            # Literal field — show exact allowed values
            allowed = " | ".join(f'"{a}"' for a in args)
            lines.append(f'  "{field_name}": {allowed},   ← MUST be one of these exactly')
        elif is_required:
            lines.append(f'  "{field_name}": "your value here",')
        else:
            lines.append(f'  "{field_name}": "your value here or null",')
    lines.append("}")
    structure = "\n".join(lines)

    return f"""Your previous JSON was rejected. Error:
  {error_detail}

Output ONLY this exact JSON structure with your values filled in.
Do NOT add extra fields. Do NOT nest the JSON. Do NOT change the field names.

Required structure:
{structure}

Task: {user_prompt}

JSON:"""


def call_structured(
    prompt: str,
    model: str,
    schema: Type[T],
    temperature: float = 0.0,
    max_retries: int = 1,
) -> dict:
    """
    Full structured output pipeline:
      1. Build a strict JSON prompt
      2. Call the model
      3. Extract JSON from the response
      4. Validate with Pydantic
      5. On failure: retry with an error-aware correction prompt

    Returns:
        {result, attempts, total_attempts, success, error}
    """
    attempts = []
    raw_text = "no response"

    for attempt in range(max_retries + 1):
        # First attempt uses the standard prompt.
        # Retries use an error-aware prompt that shows the model what it got wrong.
        if attempt == 0:
            current_prompt = build_structured_prompt(prompt, schema)
        else:
            error_msg = attempts[-1].get("error", "unknown error")
            current_prompt = build_retry_prompt(prompt, schema, error_msg)
            logger.info("call_structured retry %d with error-aware prompt", attempt)

        try:
            raw_result = chat_with_model(current_prompt, model, temperature=temperature)
            raw_text = raw_result["response"]
            metrics = raw_result["metrics"]

            json_data = extract_json_from_response(raw_text)
            validated = schema(**json_data)

            attempts.append({
                "attempt": attempt + 1,
                "raw_response": raw_text,
                "status": "success",
                "metrics": metrics,
            })
            logger.info("call_structured success: model=%s attempt=%d", model, attempt + 1)

            return {
                "result": validated.model_dump(),
                "attempts": attempts,
                "total_attempts": attempt + 1,
                "success": True,
                "error": None,
            }

        except (ValueError, json.JSONDecodeError) as e:
            attempts.append({
                "attempt": attempt + 1,
                "raw_response": raw_text,
                "status": "json_parse_failed",
                "error": str(e),
            })
            logger.warning("call_structured attempt %d JSON parse failed: %s", attempt + 1, e)
            if attempt < max_retries:
                print(f"    Attempt {attempt + 1} failed (JSON parse): {e}. Retrying...")

        except ValidationError as e:
            attempts.append({
                "attempt": attempt + 1,
                "raw_response": raw_text,
                "status": "validation_failed",
                "error": str(e),
            })
            logger.warning("call_structured attempt %d Pydantic validation failed: %s", attempt + 1, e)
            if attempt < max_retries:
                print(f"    Attempt {attempt + 1} failed (Pydantic): {e}. Retrying...")

        except Exception as e:
            attempts.append({
                "attempt": attempt + 1,
                "raw_response": "error before response",
                "status": "call_failed",
                "error": str(e),
            })
            logger.error("call_structured attempt %d unexpected error: %s", attempt + 1, e)

    return {
        "result": None,
        "attempts": attempts,
        "total_attempts": max_retries + 1,
        "success": False,
        "error": f"Failed after {max_retries + 1} attempt(s)",
    }
