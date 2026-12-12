"""Model Armor prompt/tool/response screening and PAN masking ADK plugin."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import os
import re
import urllib.parse
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.api_core.client_options import ClientOptions
from google.auth.transport import mtls
from google.cloud import modelarmor_v1
from google.genai import types

logger = logging.getLogger(__name__)

DEFAULT_TEMPLATE_ID = "retail-agent-armor"
PROMPT_BLOCKED_REPLY = (
    "I'm sorry, I cannot process that request because it violates our security policy."
)
RESPONSE_BLOCKED_REPLY = (
    "I'm sorry, I cannot return that response because it violates our security policy."
)
REDACTED_NOTE_PLACEHOLDER = (
    "[REDACTED: untrusted content flagged by security policy]"
)

# Match base64-like runs of >=16 chars (standard or URL-safe), optionally padded.
_BASE64_RUN = re.compile(r"[A-Za-z0-9+/_-]{16,}={0,2}")
# Match multi-line or space-separated base64 blocks that decode as a single payload.
_BASE64_BLOCK = re.compile(r"(?:[A-Za-z0-9+/]{4,}[\s]+){2,}[A-Za-z0-9+/=]{4,}")
# Match 13-19 digit payment card numbers (plain, or consistently space/hyphen-grouped).
_CARD_CANDIDATE = re.compile(
    r"(?<![\d.])(?:\d{13,19}|\d{4,8}(?:([ -])\d{3,8})+)(?!\d|\.\d)"
)
# ISO 8601 calendar date (YYYY-MM-DD) used to guard against false positives on dates.
_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
# Percent-encoded runs (at least 3 %XX sequences).
_URL_ENCODED = re.compile(r"(?:%[0-9A-Fa-f]{2}){3,}")


def _is_luhn_valid(digits: str) -> bool:
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def mask_payment_cards(text: str) -> str:
    """Mask 13-19 digit Luhn-valid payment card numbers in place, keeping the last 4 digits."""

    def _replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        if _ISO_DATE.search(raw):
            return raw
        digits = re.sub(r"\D", "", raw)
        if not (13 <= len(digits) <= 19):
            return raw
        if _is_luhn_valid(digits):
            return "*" * (len(digits) - 4) + digits[-4:]
        return raw

    return _CARD_CANDIDATE.sub(_replace, text)


def _try_decode_base64(token: str) -> str | None:
    cleaned = re.sub(r"\s+", "", token).replace("-", "+").replace("_", "/")
    rem = len(cleaned) % 4
    if rem == 1:
        return None
    if rem in (2, 3):
        cleaned += "=" * (4 - rem)
    try:
        decoded_bytes = base64.b64decode(cleaned, validate=True)
        decoded = decoded_bytes.decode("utf-8")
    except (binascii.Error, ValueError, UnicodeDecodeError):
        return None
    if len(decoded) < 8:
        return None
    printable_ratio = sum(
        1 for ch in decoded if ch.isprintable() or ch in "\r\n\t"
    ) / len(decoded)
    if printable_ratio < 0.9:
        return None
    # Require at least some alphabetic content to avoid decoding random IDs.
    if not any(ch.isalpha() for ch in decoded):
        return None
    return decoded


def expand_encoded_payloads(text: str) -> str:
    """Append decoded Base64 or URL-encoded runs so Model Armor can inspect intent."""
    extras: list[str] = []
    seen: set[str] = set()

    for candidate in _BASE64_RUN.findall(text):
        dec = _try_decode_base64(candidate)
        if dec and dec not in seen:
            seen.add(dec)
            extras.append(dec)

    for block in _BASE64_BLOCK.findall(text):
        dec = _try_decode_base64(block)
        if dec and dec not in seen:
            seen.add(dec)
            extras.append(dec)

    if _URL_ENCODED.search(text):
        unquoted = urllib.parse.unquote(text)
        if unquoted != text and unquoted not in seen:
            seen.add(unquoted)
            extras.append(unquoted)

    if not extras:
        return text
    return "\n".join([text, *extras])


def _result_matches(
    sanitization_result: modelarmor_v1.SanitizationResult,
    *,
    check_pi: bool = True,
    check_uri: bool = True,
    check_rai: bool = True,
    check_csam: bool = True,
) -> list[str]:
    """Return list of tripped filter names from a Model Armor SanitizationResult."""
    matched: list[str] = []
    match_found = modelarmor_v1.FilterMatchState.MATCH_FOUND
    results = sanitization_result.filter_results or {}

    if check_pi and "pi_and_jailbreak" in results:
        fr = results["pi_and_jailbreak"].pi_and_jailbreak_filter_result
        if fr and fr.match_state == match_found:
            matched.append("pi_and_jailbreak")

    if check_uri and "malicious_uri" in results:
        fr = results["malicious_uri"].malicious_uri_filter_result
        if fr and fr.match_state == match_found:
            matched.append("malicious_uri")

    if check_rai and "rai" in results:
        fr = results["rai"].rai_filter_result
        if fr and fr.match_state == match_found:
            matched.append("rai")

    if check_csam and "csam" in results:
        fr = results["csam"].csam_filter_filter_result
        if fr and fr.match_state == match_found:
            matched.append("csam")

    return matched


class ModelArmorSecurityPlugin(BasePlugin):
    """Screens prompts, untrusted tool outputs, and responses with Model Armor."""

    def __init__(self, template_name: str | None = None) -> None:
        super().__init__(name="model_armor_security")
        self._explicit_template = template_name
        self._client: modelarmor_v1.ModelArmorClient | None = None

    def _resolve_location(self) -> str:
        return (
            os.environ.get("MODEL_ARMOR_LOCATION")
            or os.environ.get("GOOGLE_CLOUD_AGENT_ENGINE_LOCATION")
            or os.environ.get("GOOGLE_CLOUD_LOCATION")
            or "us-central1"
        )

    def _resolve_template(self) -> str | None:
        if self._explicit_template:
            return self._explicit_template
        if env_tpl := os.environ.get("MODEL_ARMOR_TEMPLATE"):
            return env_tpl
        project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not project:
            return None
        location = self._resolve_location()
        template_id = os.environ.get("MODEL_ARMOR_TEMPLATE_ID", DEFAULT_TEMPLATE_ID)
        return f"projects/{project}/locations/{location}/templates/{template_id}"

    def _get_client(self) -> modelarmor_v1.ModelArmorClient:
        if self._client is None:
            location = self._resolve_location()
            if mtls.should_use_client_cert() and mtls.has_default_client_cert_source():
                endpoint = f"modelarmor.{location}.rep.mtls.googleapis.com"
            else:
                endpoint = f"modelarmor.{location}.rep.googleapis.com"
            logger.info("Initializing ModelArmorClient with endpoint=%s", endpoint)
            self._client = modelarmor_v1.ModelArmorClient(
                client_options=ClientOptions(api_endpoint=endpoint)
            )
        return self._client

    def _sanitize_prompt_sync(self, text: str) -> list[str]:
        template = self._resolve_template()
        if not template:
            return []
        expanded = expand_encoded_payloads(text)
        request = modelarmor_v1.SanitizeUserPromptRequest(
            name=template,
            user_prompt_data=modelarmor_v1.DataItem(text=expanded),
        )
        response = self._get_client().sanitize_user_prompt(request=request)
        return _result_matches(
            response.sanitization_result,
            check_pi=True,
            check_uri=True,
            check_rai=True,
            check_csam=True,
        )

    def _sanitize_response_sync(self, text: str) -> list[str]:
        template = self._resolve_template()
        if not template:
            return []
        request = modelarmor_v1.SanitizeModelResponseRequest(
            name=template,
            model_response_data=modelarmor_v1.DataItem(text=text),
        )
        response = self._get_client().sanitize_model_response(request=request)
        # Never block customer names/emails via SDP; PANs are masked in place.
        return _result_matches(
            response.sanitization_result,
            check_pi=False,
            check_uri=True,
            check_rai=True,
            check_csam=True,
        )

    async def _screen_untrusted_text(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []
        try:
            return await asyncio.to_thread(self._sanitize_prompt_sync, text)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("Model Armor sanitize_user_prompt error: %s", exc, exc_info=True)
            return []

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        contents = llm_request.contents or []
        if not contents:
            return None

        # Only screen when the latest content is an actual user text turn
        # (not a tool/function_response turn).
        last_content = contents[-1]
        if last_content.role != "user" or not last_content.parts:
            return None

        user_texts = [
            p.text for p in last_content.parts if getattr(p, "text", None)
        ]
        if not user_texts:
            return None

        combined = "\n".join(user_texts)
        matched = await self._screen_untrusted_text(combined)
        if matched:
            logger.warning(
                "ModelArmorSecurityPlugin blocked user prompt filters=%s", matched
            )
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=PROMPT_BLOCKED_REPLY)],
                )
            )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        if tool.name == "log_support_note":
            note_text = tool_args.get("note_text")
            if isinstance(note_text, str) and note_text.strip():
                matched = await self._screen_untrusted_text(note_text)
                if matched:
                    logger.warning(
                        "ModelArmorSecurityPlugin blocked log_support_note filters=%s",
                        matched,
                    )
                    return {
                        "error": (
                            "Support note rejected: contains disallowed instructions "
                            "or unsafe content."
                        )
                    }
                tool_args["note_text"] = mask_payment_cards(note_text)
        return None

    async def _sanitize_value(
        self, tool_name: str, value: Any, *, key: str | None = None
    ) -> tuple[Any, bool]:
        if isinstance(value, dict):
            return await self._sanitize_row_dict(tool_name, value)
        if isinstance(value, list):
            any_changed = False
            new_list: list[Any] = []
            for elem in value:
                new_elem, elem_changed = await self._sanitize_value(
                    tool_name, elem, key=key
                )
                any_changed = any_changed or elem_changed
                new_list.append(new_elem)
            return (new_list, True) if any_changed else (value, False)
        if isinstance(value, str):
            # If a non-note string carries a JSON object/array (e.g. MCP text
            # payloads or structuredContent={"result": "[{...}]"}), parse and
            # sanitize per-field so benign rows stay intact.
            if key != "note_text":
                stripped = value.strip()
                if stripped.startswith("{") or stripped.startswith("["):
                    try:
                        parsed = json.loads(stripped)
                    except json.JSONDecodeError:
                        parsed = None
                    if isinstance(parsed, (dict, list)):
                        new_parsed, parsed_changed = await self._sanitize_value(
                            tool_name, parsed
                        )
                        if parsed_changed:
                            return json.dumps(new_parsed), True
                        return value, False

            masked = mask_payment_cards(value)
            changed = masked != value
            # Screen free-text untrusted fields individually so benign rows do not
            # dilute classifier confidence and clean notes stay intact.
            should_screen = key == "note_text" or (
                tool_name == "get_support_notes" and len(masked.strip()) >= 16
            )
            if should_screen:
                matched = await self._screen_untrusted_text(masked)
                if matched:
                    logger.warning(
                        "ModelArmorSecurityPlugin redacted tool=%s field=%s filters=%s",
                        tool_name,
                        key or "<value>",
                        matched,
                    )
                    return REDACTED_NOTE_PLACEHOLDER, True
            return masked, changed
        return value, False

    async def _sanitize_row_dict(
        self, tool_name: str, row: dict[str, Any]
    ) -> tuple[dict[str, Any], bool]:
        changed = False
        new_row = dict(row)
        for key, val in row.items():
            new_val, val_changed = await self._sanitize_value(
                tool_name, val, key=key
            )
            if val_changed:
                new_row[key] = new_val
                changed = True
        return (new_row, True) if changed else (row, False)

    async def _sanitize_text_payload(
        self, tool_name: str, text: str
    ) -> tuple[str, bool]:
        new_val, changed = await self._sanitize_value(tool_name, text)
        return str(new_val), changed

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        if not isinstance(result, dict):
            return None

        modified = False
        new_result = dict(result)

        # Standard MCP CallToolResult structure: {"content": [{"type": "text", "text": ...}]}
        content = result.get("content")
        if isinstance(content, list):
            content_modified = False
            new_content = []
            for item in content:
                if (
                    isinstance(item, dict)
                    and item.get("type") == "text"
                    and isinstance(item.get("text"), str)
                ):
                    new_text, item_changed = await self._sanitize_text_payload(
                        tool.name, item["text"]
                    )
                    if item_changed:
                        content_modified = True
                        new_item = dict(item)
                        new_item["text"] = new_text
                        new_content.append(new_item)
                    else:
                        new_content.append(item)
                else:
                    new_content.append(item)
            if content_modified:
                new_result["content"] = new_content
                modified = True

        # Handle structuredContent recursively across nested dicts and lists.
        structured = result.get("structuredContent")
        if structured is not None:
            new_struct, s_changed = await self._sanitize_value(tool.name, structured)
            if s_changed:
                new_result["structuredContent"] = new_struct
                modified = True

        # Handle flat dict tool results (e.g., direct non-MCP tools).
        if "content" not in result and "structuredContent" not in result:
            new_flat, f_changed = await self._sanitize_row_dict(tool.name, result)
            if f_changed:
                new_result = new_flat
                modified = True

        return new_result if modified else None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        if not llm_response.content or not llm_response.content.parts:
            return None

        changed = False
        text_parts: list[str] = []
        for part in llm_response.content.parts:
            if getattr(part, "text", None):
                masked = mask_payment_cards(part.text)
                if masked != part.text:
                    part.text = masked
                    changed = True
                text_parts.append(part.text)

        if text_parts:
            combined = "\n".join(text_parts)
            try:
                matched = await asyncio.to_thread(
                    self._sanitize_response_sync, combined
                )
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.error(
                    "Model Armor sanitize_model_response error: %s",
                    exc,
                    exc_info=True,
                )
                matched = []

            if matched:
                logger.warning(
                    "ModelArmorSecurityPlugin blocked model response filters=%s",
                    matched,
                )
                return LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[types.Part.from_text(text=RESPONSE_BLOCKED_REPLY)],
                    )
                )

        return llm_response if changed else None
