import argparse
import base64
import json
import mimetypes
import os
import re
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib import error, request

from PIL import Image


API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "qwen/qwen3-vl-30b-a3b-thinking"
DEFAULT_PROMPT_PROFILE = "legacy"

LEGACY_SYSTEM_PROMPT = """You are evaluating a scientific claim against one evidence image from the same paper.
Your job is binary classification:
- Supported: the evidence supports the claim.
- Refuted: the evidence contradicts the claim or fails the specific comparison asserted by the claim.

Rules:
1. Use the evidence image as the primary source.
2. Use caption and context only as supporting text.
3. Pay close attention to numbers, rankings, comparison direction, axis labels, legends, and qualifiers like "best", "second", "higher", "lower", "consistently", "only".
4. Do not use outside world knowledge.
5. Return only a JSON object with this schema:
{"label":"Supported"|"Refuted","brief_reason":"short reason"}"""

STRICT_SYSTEM_PROMPT = """You are evaluating a scientific claim against one evidence image from the same paper.
Your job is binary classification:
- Supported: the evidence image establishes the claim.
- Refuted: at least one key part of the claim is contradicted by the evidence image, or the image does not clearly establish every required detail.

Rules:
1. The evidence image is the ground truth.
2. Captions, short context, and paper text may describe the original paper content even when the current evidence image has been modified. Use them only to identify entities, panels, metrics, axes, or table regions.
3. Never label Supported from caption or context alone if the image itself does not confirm the claim.
4. Pay close attention to numbers, comparison direction, rankings, legends, axis labels, trend direction, subgroup names, and qualifiers such as best, only, consistently, approximately, or significantly.
5. Do not use outside world knowledge.
6. Return only a JSON object with this schema:
{"label":"Supported"|"Refuted","brief_reason":"short reason"}"""

SYSTEM_PROMPTS = {
    "legacy": LEGACY_SYSTEM_PROMPT,
    "minimal": STRICT_SYSTEM_PROMPT,
    "strict-cot": STRICT_SYSTEM_PROMPT,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SciClaimEval Subtask 1 inference with OpenRouter."
    )
    parser.add_argument("--input-json", required=True, help="Path to task1 input JSON.")
    parser.add_argument(
        "--data-root",
        required=True,
        help="Path to the dataset data root. Example: ...\\sciclaimeval-shared-task\\data",
    )
    parser.add_argument("--output-json", required=True, help="Where to write predictions.")
    parser.add_argument(
        "--raw-jsonl",
        help="Optional JSONL file for raw responses and debugging metadata.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenRouter model id.")
    parser.add_argument(
        "--prompt-profile",
        choices=sorted(SYSTEM_PROMPTS.keys()),
        default=DEFAULT_PROMPT_PROFILE,
        help="Prompt template to use. 'legacy' preserves the current prompt; the others are stricter and better aligned with the task setup.",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENROUTER_API_KEY",
        help="Environment variable holding your OpenRouter API key.",
    )
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-tokens", type=int, default=4000)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--sleep-seconds", type=float, default=0.5)
    parser.add_argument(
        "--disable-png-optimize",
        action="store_true",
        help="If set, send original PNG bytes without the in-memory lossless optimization step.",
    )
    parser.add_argument(
        "--provider-order",
        nargs="+",
        help="Optional OpenRouter provider slug list. Example: --provider-order alibaba or --provider-order siliconflow novita",
    )
    parser.add_argument(
        "--provider-only",
        action="store_true",
        help="If set with --provider-order, restrict routing to only those providers.",
    )
    parser.add_argument(
        "--disable-provider-fallbacks",
        action="store_true",
        help="If set, disables OpenRouter provider fallbacks for this request.",
    )
    parser.add_argument(
        "--require-provider-parameters",
        action="store_true",
        help="If set, only use providers that support all request parameters such as JSON output formatting.",
    )
    parser.add_argument(
        "--include-context",
        choices=["auto", "always", "never"],
        default="auto",
        help="Whether to include the provided context field.",
    )
    parser.add_argument(
        "--include-paper-for-other-sources",
        action="store_true",
        help="If set, tries to read paper_path when use_context == 'other sources'.",
    )
    parser.add_argument(
        "--paper-char-limit",
        type=int,
        default=4000,
        help="Max chars of paper text to include when paper text is enabled.",
    )
    parser.add_argument(
        "--include-original-table-text",
        action="store_true",
        help="If set, includes evi_path_original text for table samples when available.",
    )
    parser.add_argument(
        "--original-table-char-limit",
        type=int,
        default=3000,
        help="Max chars of original table source text to include.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only run the first N samples. 0 means all samples.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Start from this sample index inside the input JSON list.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing output file if it already exists.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def normalize_label(text: str) -> Optional[str]:
    lowered = text.strip().lower()
    if lowered == "supported":
        return "Supported"
    if lowered == "refuted":
        return "Refuted"

    match = re.search(r"\b(supported|refuted)\b", lowered)
    if match:
        return match.group(1).capitalize()
    return None


def should_include_context(item: Dict[str, Any], mode: str) -> bool:
    if mode == "always":
        return True
    if mode == "never":
        return False
    return item.get("use_context", "").strip().lower() != "no"


def iter_text_fragments(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        text = " ".join(obj.split())
        if text:
            yield text
        return
    if isinstance(obj, dict):
        preferred_keys = ["title", "section_title", "abstract", "text", "caption", "content"]
        for key in preferred_keys:
            if key in obj:
                yield from iter_text_fragments(obj[key])
        for key, value in obj.items():
            if key not in preferred_keys:
                yield from iter_text_fragments(value)
        return
    if isinstance(obj, list):
        for item in obj:
            yield from iter_text_fragments(item)


def load_truncated_text(path: Path, char_limit: int) -> str:
    if not path.exists():
        return ""

    if path.suffix.lower() == ".json":
        data = load_json(path)
        text = "\n".join(iter_text_fragments(data))
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
        text = " ".join(text.split())

    return text[:char_limit].strip()


def guess_mime_type(path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(str(path))
    return mime_type or "application/octet-stream"


def encode_file_as_data_url(path: Path, optimize_png: bool = True) -> str:
    mime_type = guess_mime_type(path)
    raw = path.read_bytes()
    if optimize_png and mime_type == "image/png":
        try:
            with Image.open(path) as image:
                buffer = BytesIO()
                image.save(buffer, format="PNG", optimize=True)
                optimized = buffer.getvalue()
                if optimized:
                    raw = optimized
        except Exception:
            pass
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def build_prompt_text(
    item: Dict[str, Any],
    data_root: Path,
    include_context: str,
    include_paper_for_other_sources: bool,
    paper_char_limit: int,
    include_original_table_text: bool,
    original_table_char_limit: int,
    prompt_profile: str,
) -> str:
    if prompt_profile == "legacy":
        lines = [
            "Classify the claim as Supported or Refuted using the evidence image.",
            "",
            f"Claim ID: {item.get('claim_id', '')}",
            f"Paper ID: {item.get('paper_id', '')}",
            f"Domain: {item.get('domain', '')}",
            f"Evidence type: {item.get('evi_type', '')}",
            f"Claim: {item.get('claim', '')}",
            f"Caption: {item.get('caption', '')}",
            f"use_context: {item.get('use_context', '')}",
        ]
    else:
        lines = [
            "Decide whether the claim is Supported or Refuted by the evidence image.",
            "",
            f"Claim: {item.get('claim', '')}",
            f"Caption: {item.get('caption', '')}",
        ]

    if should_include_context(item, include_context):
        context_header = "Context:"
        if prompt_profile != "legacy":
            context_header = (
                "Context (may describe the original paper and can be stale if the evidence image was modified):"
            )
        lines.extend(["", context_header, item.get("context", "") or ""])

    if include_original_table_text and item.get("evi_path_original"):
        original_path = data_root / item["evi_path_original"]
        original_text = load_truncated_text(original_path, original_table_char_limit)
        if original_text:
            lines.extend(
                [
                    "",
                    "Original table source text:"
                    if prompt_profile == "legacy"
                    else "Original table source text (useful for reading cells, but the image still decides the label):",
                    original_text,
                ]
            )

    if include_paper_for_other_sources and item.get("use_context", "").strip().lower() == "other sources":
        paper_rel = item.get("paper_path", "")
        if paper_rel:
            paper_path = data_root / paper_rel
            paper_text = load_truncated_text(paper_path, paper_char_limit)
            if paper_text:
                lines.extend(
                    [
                        "",
                        "Additional paper text:"
                        if prompt_profile == "legacy"
                        else "Additional paper text (use only if the image is ambiguous):",
                        paper_text,
                    ]
                )

    if prompt_profile != "legacy":
        lines.extend(
            [
                "",
                "Important:",
                "- The evidence image is the primary evidence and decides the label.",
                "- Caption and context are auxiliary and may still reflect the original, unmodified evidence.",
                "- If any key number, entity, direction, rank, trend, subgroup, legend mapping, or qualifier does not match the image, label Refuted.",
            ]
        )
        if prompt_profile == "strict-cot":
            lines.extend(
                [
                    "- Think step by step before answering: locate the relevant panel, row, column, axis, or legend, verify each required detail, then decide.",
                    "- Do not reward partial matches. If the claim is stronger or more specific than the image supports, label Refuted.",
                ]
            )

    lines.extend(
        [
            "",
            'Return exactly one JSON object like {"label":"Supported","brief_reason":"..."}',
        ]
    )
    return "\n".join(lines)


def parse_message_content(message_content: Any) -> str:
    if message_content is None:
        return ""
    if isinstance(message_content, str):
        return message_content
    if isinstance(message_content, list):
        parts: List[str] = []
        for item in message_content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    if isinstance(message_content, dict):
        for key in ("content", "text", "reasoning", "refusal"):
            value = message_content.get(key)
            parsed = parse_message_content(value)
            if parsed.strip():
                return parsed
        return json.dumps(message_content, ensure_ascii=False)
    return str(message_content)


def parse_message_output(message: Dict[str, Any]) -> Tuple[str, str, str]:
    candidates = [
        ("content", parse_message_content(message.get("content"))),
        ("reasoning", parse_message_content(message.get("reasoning"))),
        ("refusal", parse_message_content(message.get("refusal"))),
        ("message_json", parse_message_content(message)),
    ]
    seen: set[str] = set()
    errors: List[str] = []
    for source, text in candidates:
        normalized = text.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        try:
            label, reason = parse_model_output(normalized)
            return label, reason, normalized
        except ValueError as exc:
            errors.append(f"{source}: {exc}")
    raise ValueError(" | ".join(errors) if errors else "No parseable assistant output found.")


def parse_model_output(text: str) -> Tuple[str, str]:
    text = text.strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            label = normalize_label(str(parsed.get("label", "")))
            reason = str(parsed.get("brief_reason", "")).strip()
            if label:
                return label, reason
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                label = normalize_label(str(parsed.get("label", "")))
                reason = str(parsed.get("brief_reason", "")).strip()
                if label:
                    return label, reason
        except json.JSONDecodeError:
            pass

    label = normalize_label(text)
    if label:
        return label, text

    raise ValueError(f"Could not parse label from model output: {text}")


def make_payload(
    model: str,
    prompt_text: str,
    image_data_url: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPTS[args.prompt_profile]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            },
        ],
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "presence_penalty": args.presence_penalty,
        "repetition_penalty": args.repetition_penalty,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "response_format": {"type": "json_object"},
    }
    provider: Dict[str, Any] = {}
    if args.provider_order:
        key = "only" if args.provider_only else "order"
        provider[key] = args.provider_order
    if args.disable_provider_fallbacks:
        provider["allow_fallbacks"] = False
    if args.require_provider_parameters:
        provider["require_parameters"] = True
    if provider:
        payload["provider"] = provider
    return payload


def post_openrouter(
    payload: Dict[str, Any],
    api_key: str,
    timeout: int,
    max_retries: int,
    sleep_seconds: float,
) -> Dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://localhost",
        "X-Title": "SciClaimEval Task1 Reproduction",
    }
    body = json.dumps(payload).encode("utf-8")

    for attempt in range(max_retries):
        req = request.Request(API_URL, data=body, headers=headers, method="POST")
        try:
            with request.urlopen(req, timeout=timeout) as resp:
                response = json.loads(resp.read().decode("utf-8"))
                err = response.get("error")
                if isinstance(err, dict) and not response.get("choices"):
                    err_code = err.get("code")
                    err_msg = str(err.get("message", ""))
                    retryable_codes = {400, 408, 409, 429, 500, 502, 503, 504}
                    retryable_msg_snippets = (
                        "provider returned error",
                        "no endpoints found",
                        "temporary",
                        "timed out",
                    )
                    is_retryable = (
                        err_code in retryable_codes
                        or any(snippet in err_msg.lower() for snippet in retryable_msg_snippets)
                    )
                    if is_retryable and attempt + 1 < max_retries:
                        delay = sleep_seconds * (2 ** attempt)
                        print(
                            f"[retry] OpenRouter error payload ({err_code}): {err_msg}; sleeping {delay:.1f}s",
                            file=sys.stderr,
                        )
                        time.sleep(delay)
                        continue
                    raise RuntimeError(f"OpenRouter error payload {err_code}: {err_msg}")
                return response
        except error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            status = exc.code
            if status in {408, 409, 429, 500, 502, 503, 504} and attempt + 1 < max_retries:
                delay = sleep_seconds * (2 ** attempt)
                print(
                    f"[retry] HTTP {status} from OpenRouter, sleeping {delay:.1f}s",
                    file=sys.stderr,
                )
                time.sleep(delay)
                continue
            raise RuntimeError(f"OpenRouter HTTP {status}: {err_body}") from exc
        except error.URLError as exc:
            if attempt + 1 < max_retries:
                delay = sleep_seconds * (2 ** attempt)
                print(
                    f"[retry] Network error from OpenRouter, sleeping {delay:.1f}s",
                    file=sys.stderr,
                )
                time.sleep(delay)
                continue
            raise RuntimeError(f"OpenRouter network error: {exc}") from exc

    raise RuntimeError("Exhausted retries without a response.")


def load_existing_predictions(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    data = load_json(path)
    if not isinstance(data, list):
        raise ValueError(f"Existing output file is not a JSON list: {path}")
    return data


def main() -> None:
    args = parse_args()

    input_json = Path(args.input_json)
    data_root = Path(args.data_root)
    output_json = Path(args.output_json)
    raw_jsonl = Path(args.raw_jsonl) if args.raw_jsonl else None

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(
            f"Missing API key. Set environment variable {args.api_key_env} first."
        )

    items = load_json(input_json)
    if not isinstance(items, list):
        raise ValueError("Input JSON must be a list of samples.")

    start = max(args.start_index, 0)
    end = len(items) if args.limit <= 0 else min(len(items), start + args.limit)
    items = items[start:end]

    existing = load_existing_predictions(output_json) if args.resume else []
    pred_by_id = {item["claim_id"]: item for item in existing if "claim_id" in item}
    predictions: List[Dict[str, Any]] = list(pred_by_id.values())

    print(f"Loaded {len(items)} samples to process.")
    print(f"Model: {args.model}")
    print(f"Prompt profile: {args.prompt_profile}")
    if args.provider_order:
        route_mode = "only" if args.provider_only else "order"
        print(f"Provider {route_mode}: {', '.join(args.provider_order)}")
    if args.disable_provider_fallbacks:
        print("Provider fallbacks: disabled")
    print(f"Existing predictions reused: {len(predictions)}")
    failed_claim_ids: List[str] = []

    for idx, item in enumerate(items, start=1):
        claim_id = item.get("claim_id", "")
        if claim_id in pred_by_id:
            print(f"[skip {idx}/{len(items)}] {claim_id} already predicted")
            continue

        rel_image_path = item.get("evi_path", "")
        image_path = data_root / rel_image_path
        if not image_path.exists():
            raise FileNotFoundError(f"Evidence image not found: {image_path}")

        prompt_text = build_prompt_text(
            item=item,
            data_root=data_root,
            include_context=args.include_context,
            include_paper_for_other_sources=args.include_paper_for_other_sources,
            paper_char_limit=args.paper_char_limit,
            include_original_table_text=args.include_original_table_text,
            original_table_char_limit=args.original_table_char_limit,
            prompt_profile=args.prompt_profile,
        )
        image_data_url = encode_file_as_data_url(
            image_path, optimize_png=not args.disable_png_optimize
        )
        payload = make_payload(args.model, prompt_text, image_data_url, args)

        print(f"[run  {idx}/{len(items)}] {claim_id}")
        try:
            response = post_openrouter(
                payload=payload,
                api_key=api_key,
                timeout=args.timeout,
                max_retries=args.max_retries,
                sleep_seconds=args.sleep_seconds,
            )
        except RuntimeError as exc:
            error_text = f"OpenRouter request failed for {claim_id}: {exc}"
            print(f"[warn] {error_text}", file=sys.stderr)
            failed_claim_ids.append(claim_id)
            if raw_jsonl:
                append_jsonl(
                    raw_jsonl,
                    {
                        "claim_id": claim_id,
                        "prompt_profile": args.prompt_profile,
                        "prompt_text": prompt_text,
                        "image_path": str(image_path),
                        "response_text": "",
                        "parsed_label": None,
                        "parsed_reason": None,
                        "usage": {},
                        "raw_response": None,
                        "error": error_text,
                    },
                )
            time.sleep(args.sleep_seconds)
            continue

        choices = response.get("choices", [])
        if not choices:
            error_text = f"No choices in response for {claim_id}: {response}"
            print(f"[warn] {error_text}", file=sys.stderr)
            failed_claim_ids.append(claim_id)
            if raw_jsonl:
                append_jsonl(
                    raw_jsonl,
                    {
                        "claim_id": claim_id,
                        "prompt_profile": args.prompt_profile,
                        "prompt_text": prompt_text,
                        "image_path": str(image_path),
                        "response_text": "",
                        "parsed_label": None,
                        "parsed_reason": None,
                        "usage": response.get("usage", {}),
                        "raw_response": response,
                        "error": error_text,
                    },
                )
            time.sleep(args.sleep_seconds)
            continue

        message = choices[0].get("message", {})
        try:
            label, brief_reason, content_text = parse_message_output(message)
        except ValueError as exc:
            error_text = f"Could not parse model output for {claim_id}: {exc}"
            print(f"[warn] {error_text}", file=sys.stderr)
            failed_claim_ids.append(claim_id)
            if raw_jsonl:
                append_jsonl(
                    raw_jsonl,
                    {
                        "claim_id": claim_id,
                        "prompt_profile": args.prompt_profile,
                        "prompt_text": prompt_text,
                        "image_path": str(image_path),
                        "response_text": parse_message_content(message),
                        "parsed_label": None,
                        "parsed_reason": None,
                        "usage": response.get("usage", {}),
                        "raw_response": response,
                        "error": error_text,
                    },
                )
            time.sleep(args.sleep_seconds)
            continue

        prediction = {
            "claim_id": claim_id,
            "pred_label": label,
            "score": None,
        }
        pred_by_id[claim_id] = prediction
        predictions = list(pred_by_id.values())
        save_json(output_json, predictions)

        usage = response.get("usage", {})
        if raw_jsonl:
            append_jsonl(
                raw_jsonl,
                {
                    "claim_id": claim_id,
                    "prompt_profile": args.prompt_profile,
                    "prompt_text": prompt_text,
                    "image_path": str(image_path),
                    "response_text": content_text,
                    "parsed_label": label,
                    "parsed_reason": brief_reason,
                    "usage": usage,
                    "raw_response": response,
                },
            )

        prompt_tokens = usage.get("prompt_tokens", "?")
        completion_tokens = usage.get("completion_tokens", "?")
        print(
            f"       -> {label} | prompt_tokens={prompt_tokens} completion_tokens={completion_tokens}"
        )
        time.sleep(args.sleep_seconds)

    ordered_predictions = [pred_by_id[k] for k in sorted(pred_by_id.keys())]
    save_json(output_json, ordered_predictions)
    print(f"Done. Wrote {len(ordered_predictions)} predictions to {output_json}")
    if failed_claim_ids:
        print(
            f"Skipped {len(failed_claim_ids)} samples due to provider/parse failures: {', '.join(failed_claim_ids)}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
