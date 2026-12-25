"""
GIKFix AI Agent Module — Powered by Google Gemini 3.8 Flash
Provides:
  - Shared Gemini 3.8 Flash REST client (zero external pip dependencies)
  - Optional Gemini `thinkingConfig`, configurable timeouts, and multimodal `inlineData`
  - Real structured `tools` / `functionDeclarations` -> `functionCall` -> `functionResponse` loop
  - Full CS325 orchestration via `ai.subagents.GIKFixOrchestrator` (RAG + Skills + Tools + MCP + YOLO)
  - Seamless offline deterministic fallback when no API key is configured
"""

import json
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from .llm_config import (
    DEFAULT_GEMINI_MODEL,
    get_api_key,
    get_fallback_models,
    get_gemini_model,
    get_model_display_name,
    get_thinking_level,
    get_timeout_seconds,
    set_api_key,
)
from .nlp_router import route_complaint
from .prioritization import prioritize_complaint

SYSTEM_PROMPT = """You are the GIKFix AI Orchestrator, a dynamic campus maintenance assistant for the Ghulam Ishaq Khan Institute of Engineering Sciences and Technology (GIKI).

YOUR RESPONSIBILITIES:
1. Directly address the user's ACTUAL reported issue across GIKI's four maintenance departments: IT, Electrical, Plumbing, and Hostel. Never substitute unrelated canned checklists (for example, never return Wi-Fi, circuit-breaker, or geyser steps when a user reports a broken bed or another distinct issue).
2. Ground answers in retrieved RAG excerpts, matched SKILL.md SOPs, and live MCP/tool results ONLY when they are directly relevant to the user's problem. If no retrieved SOP applies, reason dynamically from campus maintenance best practices and guide the user toward logging a ticket.
3. Never fabricate ticket statuses, technician names, or claim a tool call succeeded if it returned an error or not-found result.
4. When image attachments or YOLO detections are supplied, carefully analyze every detected object (label, confidence, bounding box) together with the raw image to determine hazards, department, priority, and SLA.
5. Highlight life-safety warnings prominently (sparking sockets, smoke, gas leaks, burst pipes, flooding, sharp/collapsing structures).
6. Conclude with a clear, specific next action (practical safe self-help when truly applicable, or formal maintenance ticket dispatch when physical repair/technician action is required).
"""


def _extract_candidate_parts(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    candidates = data.get("candidates", [])
    if not candidates:
        return []
    return candidates[0].get("content", {}).get("parts", []) or []


def _extract_visible_text(parts: List[Dict[str, Any]]) -> str:
    """Extracts non-thought text parts from Gemini 3.x responses."""
    chunks = []
    for part in parts:
        if part.get("thought") is True:
            continue
        if "text" in part and part["text"]:
            chunks.append(part["text"])
    return "\n".join(chunks).strip()


def _apply_thinking_config(gen_config: Dict[str, Any]) -> None:
    level = get_thinking_level()
    if level:
        gen_config["thinkingConfig"] = {"thinkingLevel": level}


def _post_gemini_generate(
    payload: Dict[str, Any],
    api_key: str,
    model: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str]]:
    """POSTs a generateContent payload across configured model fallback order."""
    timeout = get_timeout_seconds()
    last_error = None
    for model_name in get_fallback_models(model):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        body_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body_bytes,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                res_body = response.read().decode("utf-8")
                return json.loads(res_body), model_name, None
        except urllib.error.HTTPError as e:
            try:
                err_content = e.read().decode("utf-8")
            except Exception:
                err_content = ""
            # If thinkingConfig is rejected by an older/alternate model, retry once without it
            if e.code == 400 and "thinkingConfig" in payload.get("generationConfig", {}):
                retry_payload = json.loads(json.dumps(payload))
                retry_payload["generationConfig"].pop("thinkingConfig", None)
                try:
                    retry_req = urllib.request.Request(
                        url,
                        data=json.dumps(retry_payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(retry_req, timeout=timeout) as resp2:
                        return json.loads(resp2.read().decode("utf-8")), model_name, None
                except Exception as e2:
                    last_error = f"HTTP {e.code} (retry failed): {e2}"
                    continue
            last_error = f"HTTP {e.code}: {err_content}"
            continue
        except Exception as e:
            last_error = str(e)
            continue
    return None, None, last_error


def call_gemini_json(
    prompt: str,
    system_instruction: Optional[str] = None,
    api_key: Optional[str] = None,
    response_schema: Optional[Dict[str, Any]] = None,
    model: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Calls Gemini 3.8 Flash in JSON mode for structured reasoning and parsing."""
    key = api_key or get_api_key()
    if not key:
        return None

    gen_config: Dict[str, Any] = {
        "temperature": 0.2,
        "responseMimeType": "application/json",
    }
    if response_schema:
        gen_config["responseSchema"] = response_schema
    _apply_thinking_config(gen_config)

    payload: Dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": gen_config,
    }
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

    data, _used_model, _err = _post_gemini_generate(payload, api_key=key, model=model)
    if not data:
        return None

    parts = _extract_candidate_parts(data)
    text = _extract_visible_text(parts)
    if not text:
        return None
    try:
        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))
        return json.loads(text)
    except Exception:
        return None


def _execute_tool_via_mcp(fn_name: str, fn_args: Dict[str, Any], call_id: int) -> Dict[str, Any]:
    """Executes a Gemini functionCall through the GIKFix MCP JSON-RPC 2.0 server."""
    from mcp_server import handle_mcp_request

    rpc_resp = handle_mcp_request({
        "jsonrpc": "2.0",
        "id": call_id,
        "method": "tools/call",
        "params": {"name": fn_name, "arguments": fn_args or {}},
    }) or {}

    if "error" in rpc_resp:
        return {
            "ok": False,
            "tool": fn_name,
            "arguments": fn_args or {},
            "error": rpc_resp["error"].get("message", "MCP JSON-RPC error"),
            "transport": "mcp-jsonrpc-2.0",
        }

    result_block = rpc_resp.get("result") or {}
    is_error = bool(result_block.get("isError", False))
    content = result_block.get("content") or []
    text_payload = content[0].get("text", "") if content else ""
    parsed: Any = text_payload
    try:
        parsed = json.loads(text_payload) if text_payload else {}
    except Exception:
        parsed = {"raw": text_payload}

    if is_error:
        err_msg = parsed.get("error") if isinstance(parsed, dict) else str(parsed)
        return {
            "ok": False,
            "tool": fn_name,
            "arguments": fn_args or {},
            "error": err_msg or "Tool returned error",
            "transport": "mcp-jsonrpc-2.0",
        }

    return {
        "ok": True,
        "tool": fn_name,
        "arguments": fn_args or {},
        "result": parsed,
        "transport": "mcp-jsonrpc-2.0",
    }


def call_gemini_with_tools_detailed(
    prompt: str,
    system_instruction: str = SYSTEM_PROMPT,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    image_base64: Optional[str] = None,
    image_mime_type: str = "image/png",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    enable_tools: bool = True,
    max_tool_rounds: int = 3,
) -> Dict[str, Any]:
    """
    Executes a Gemini generateContent call supporting:
      - Multimodal image input (`inlineData`)
      - Multi-round `functionCall` -> MCP JSON-RPC `tools/call` -> `functionResponse` loop
      - Explicit error propagation so failures are never masked by canned fallbacks.
    """
    key = api_key or get_api_key()
    model_name = model or get_gemini_model()
    if not key:
        return {
            "reply": None,
            "tool_calls": [],
            "model": model_name,
            "error": None,
            "configured": False,
        }

    contents: List[Dict[str, Any]] = []
    if conversation_history:
        for msg in conversation_history[-6:]:
            role = "user" if msg.get("role") == "user" else "model"
            txt = (msg.get("text") or "").strip()
            if txt:
                contents.append({"role": role, "parts": [{"text": txt}]})

    user_parts: List[Dict[str, Any]] = [{"text": prompt}]
    if image_base64:
        user_parts.append({
            "inlineData": {
                "mimeType": image_mime_type,
                "data": image_base64,
            }
        })
    contents.append({"role": "user", "parts": user_parts})

    gen_config: Dict[str, Any] = {
        "temperature": 0.35,
        "topK": 40,
        "topP": 0.95,
        "maxOutputTokens": 900,
    }
    _apply_thinking_config(gen_config)

    tools_spec = None
    if enable_tools:
        from .tools import global_tools
        tools_spec = [{"functionDeclarations": global_tools.get_gemini_declarations()}]

    executed_calls: List[Dict[str, Any]] = []
    used_model = model_name
    rpc_seq = 1

    for _round in range(max_tool_rounds + 1):
        payload: Dict[str, Any] = {
            "contents": contents,
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "generationConfig": gen_config,
        }
        if tools_spec:
            payload["tools"] = tools_spec

        data, resolved_model, err = _post_gemini_generate(payload, api_key=key, model=used_model)
        if not data:
            if err:
                print(f"[Gemini Agent] API call failed: {err}")
            return {
                "reply": None,
                "tool_calls": executed_calls,
                "model": used_model,
                "error": err or "Gemini API returned an empty response.",
                "configured": True,
            }
        if resolved_model:
            used_model = resolved_model

        parts = _extract_candidate_parts(data)
        function_calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not function_calls or not enable_tools:
            visible = _extract_visible_text(parts)
            return {
                "reply": visible or None,
                "tool_calls": executed_calls,
                "model": used_model,
                "error": None if visible else "Gemini returned a candidate with no text output.",
                "configured": True,
            }

        # Append model turn and execute requested tool calls through MCP JSON-RPC 2.0
        contents.append({"role": "model", "parts": parts})
        response_parts = []
        for fc in function_calls:
            fn_name = fc.get("name", "")
            fn_args = fc.get("args") or {}
            outcome = _execute_tool_via_mcp(fn_name, fn_args, rpc_seq)
            rpc_seq += 1
            executed_calls.append(outcome)
            response_parts.append({
                "functionResponse": {
                    "name": fn_name,
                    "response": {"result": outcome.get("result", outcome)},
                }
            })
        contents.append({"role": "user", "parts": response_parts})

    return {
        "reply": None,
        "tool_calls": executed_calls,
        "model": used_model,
        "error": f"Exceeded maximum tool-calling rounds ({max_tool_rounds}) without a final text reply.",
        "configured": True,
    }


def call_gemini_with_tools(
    prompt: str,
    system_instruction: str = SYSTEM_PROMPT,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    image_base64: Optional[str] = None,
    image_mime_type: str = "image/png",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    enable_tools: bool = True,
    max_tool_rounds: int = 3,
) -> Tuple[Optional[str], List[Dict[str, Any]], str]:
    """Backwards-compatible tuple wrapper around `call_gemini_with_tools_detailed`."""
    res = call_gemini_with_tools_detailed(
        prompt=prompt,
        system_instruction=system_instruction,
        conversation_history=conversation_history,
        image_base64=image_base64,
        image_mime_type=image_mime_type,
        api_key=api_key,
        model=model,
        enable_tools=enable_tools,
        max_tool_rounds=max_tool_rounds,
    )
    return res["reply"], res["tool_calls"], res["model"]


class GeminiMaintenanceAgent:
    def __init__(self, model: Optional[str] = None):
        self.model = model or get_gemini_model()

    def query_gemini_api(
        self,
        prompt: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        api_key: Optional[str] = None,
        image_base64: Optional[str] = None,
        image_mime_type: str = "image/png",
    ) -> Optional[str]:
        reply, _calls, _used = call_gemini_with_tools(
            prompt=prompt,
            conversation_history=conversation_history,
            image_base64=image_base64,
            image_mime_type=image_mime_type,
            api_key=api_key,
            model=self.model,
            enable_tools=True,
        )
        return reply

    def process_message(
        self,
        message: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        client_api_key: Optional[str] = None,
        yolo_result: Optional[Dict[str, Any]] = None,
        image_base64: Optional[str] = None,
        image_mime_type: str = "image/png",
        user_profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Delegates to the modular GIKFix multi-agent orchestrator."""
        from .subagents import global_orchestrator
        return global_orchestrator.run(
            message=message,
            conversation_history=conversation_history,
            api_key=client_api_key,
            yolo_result=yolo_result,
            image_base64=image_base64,
            image_mime_type=image_mime_type,
            model=self.model,
            user_profile=user_profile,
        )


# Global Agent Singleton
global_gemini_agent = GeminiMaintenanceAgent()


def chat_with_gemini_agent(
    message: str,
    history: Optional[List[Dict[str, str]]] = None,
    api_key: Optional[str] = None,
    yolo_result: Optional[Dict[str, Any]] = None,
    image_base64: Optional[str] = None,
    image_mime_type: str = "image/png",
    user_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return global_gemini_agent.process_message(
        message=message,
        conversation_history=history,
        client_api_key=api_key,
        yolo_result=yolo_result,
        image_base64=image_base64,
        image_mime_type=image_mime_type,
        user_profile=user_profile,
    )
