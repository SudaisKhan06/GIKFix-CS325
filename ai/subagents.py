"""
GIKFix Specialized Multi-Agent Orchestrator (Gemini 3.8 Flash)
Implements 3 modular sub-agents behind `GIKFixOrchestrator`:
  1. VisionTriageSubAgent    — auto-triggered whenever an image is uploaded; consumes
     YOLO structured detections + raw image + user message.
  2. ConciergeSubAgent       — 24/7 AI Concierge for grounded RAG self-help, live
     SQLite ticket status lookup, and conversational campus maintenance support.
  3. ComplaintWriterSubAgent — escalation, life-safety hazard triage, and formal
     complaint preparation/dispatch.

All tool executions flow through the GIKFix MCP JSON-RPC 2.0 server (`tools/call`).
When live Gemini inference is unavailable or fails, the orchestrator surfaces the
exact status/error transparently and NEVER masks failures with hardcoded domain
troubleshooting templates.
"""

import json
import re
from typing import Any, Dict, List, Optional

from .llm_config import get_api_key, get_gemini_model, get_model_display_name
from .rag import global_rag
from .skills import global_skills


def _call_mcp_tool(tool_name: str, arguments: Optional[Dict[str, Any]] = None, call_id: int = 1) -> Dict[str, Any]:
    """Invokes a registered GIKFix tool through the MCP JSON-RPC 2.0 server (`tools/call`)."""
    from mcp_server import handle_mcp_request

    args = arguments or {}
    rpc_resp = handle_mcp_request({
        "jsonrpc": "2.0",
        "id": call_id,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": args},
    }) or {}

    if "error" in rpc_resp:
        return {
            "ok": False,
            "tool": tool_name,
            "arguments": args,
            "error": rpc_resp["error"].get("message", "MCP JSON-RPC error"),
            "transport": "mcp-jsonrpc-2.0",
        }

    result_block = rpc_resp.get("result") or {}
    is_error = bool(result_block.get("isError", False))
    content = result_block.get("content") or []
    text_payload = content[0].get("text", "") if content else ""
    parsed: Any = {}
    if text_payload:
        try:
            parsed = json.loads(text_payload)
        except Exception:
            parsed = {"raw": text_payload}

    if is_error:
        err_msg = parsed.get("error") if isinstance(parsed, dict) else str(parsed)
        return {
            "ok": False,
            "tool": tool_name,
            "arguments": args,
            "error": err_msg or "Tool execution failed",
            "transport": "mcp-jsonrpc-2.0",
        }

    return {
        "ok": True,
        "tool": tool_name,
        "arguments": args,
        "result": parsed,
        "transport": "mcp-jsonrpc-2.0",
    }


def _lookup_department_contact(department: str) -> Optional[Dict[str, Any]]:
    """Reads live department contact metadata from SQLite `departments` table."""
    if not department:
        return None
    try:
        from backend.db import get_db_connection
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(
            "SELECT code, name, head_name, contact_ext, avg_sla_hours FROM departments WHERE LOWER(code) = LOWER(?)",
            (department,),
        )
        row = cur.fetchone()
        conn.close()
        return dict(row) if row else None
    except Exception:
        return None


def _merge_overlapping_chunks(chunks: List[Dict[str, Any]]) -> str:
    """Joins consecutive RAG chunks from the same document while removing word-level overlap."""
    ordered = sorted(chunks, key=lambda h: h.get("chunk_id", ""))
    merged_words: List[str] = []
    for chunk in ordered[:3]:
        words = (chunk.get("excerpt") or "").split()
        if not words:
            continue
        if not merged_words:
            merged_words.extend(words)
            continue
        overlap = 0
        max_k = min(30, len(merged_words), len(words))
        for k in range(max_k, 0, -1):
            if merged_words[-k:] == words[:k]:
                overlap = k
                break
        merged_words.extend(words[overlap:])
    return " ".join(merged_words)


def _sanitize_error_for_display(err: Optional[str]) -> str:
    if not err:
        return "Unknown model inference error."
    compact = re.sub(r"\s+", " ", str(err)).strip()
    return compact[:220] + ("..." if len(compact) > 220 else "")


class BaseSubAgent:
    name: str = "BaseSubAgent"
    role: str = "General Maintenance Assistant"
    system_prompt: str = "You are a specialized GIKFix campus maintenance sub-agent."

    def describe(self) -> Dict[str, str]:
        return {
            "name": self.name,
            "role": self.role,
            "model": get_gemini_model(),
        }


class VisionTriageSubAgent(BaseSubAgent):
    name = "VisionTriageSubAgent"
    role = "Multimodal YOLO + Gemini 3.8 Flash hazard & defect triage"
    system_prompt = (
        "You are the GIKFix Vision Triage Sub-Agent powered by Gemini 3.8 Flash. "
        "You receive structured YOLO object detections (labels, confidence, bounding boxes) "
        "alongside the uploaded maintenance photo and user description. "
        "Analyze hazards accurately from the actual image and detections, identify the responsible "
        "GIKI department (IT, Electrical, Plumbing, Hostel), recommend priority & SLA, "
        "and propose a concise formal ticket. Never fabricate detections that were not observed."
    )

    def run(
        self,
        message: str,
        yolo_result: Dict[str, Any],
        image_base64: Optional[str] = None,
        image_mime_type: str = "image/png",
        history: Optional[List[Dict[str, str]]] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        user_profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        detections = yolo_result.get("detections", [])
        labels = [d["label"] for d in detections]
        hint_dept = yolo_result.get("department_hint")
        fault_profile = yolo_result.get("fault_profile")
        enriched_text = " ".join(filter(None, [
            message.strip(),
            f"Detected maintenance fault: {fault_profile['fault_class']} ({fault_profile['title']})" if fault_profile else "",
            f"Detected objects: {', '.join(labels)}" if labels else "",
        ]))

        routing_call = _call_mcp_tool("classify_complaint", {"text": enriched_text or "maintenance photo"}, call_id=1)
        routing = dict(routing_call.get("result") or {"department": hint_dept or "Hostel", "confidence": 0.5})
        if fault_profile:
            routing["department"] = fault_profile["department"]
            routing["confidence"] = max(float(routing.get("confidence", 0.7)), float(fault_profile.get("confidence", 0.85)))
        elif hint_dept and routing.get("confidence", 0) < 0.65:
            routing["department"] = hint_dept

        prio_call = _call_mcp_tool("prioritize_complaint", {"text": enriched_text or "maintenance photo"}, call_id=2)
        prio = dict(prio_call.get("result") or {"priority": "Medium", "priority_score": 50, "sla_hours": 24})
        if fault_profile and fault_profile.get("priority") == "Critical":
            prio["priority"] = "Critical"
            prio["priority_score"] = max(int(prio.get("priority_score", 85)), 92)
            prio["sla_hours"] = 1
        elif fault_profile and fault_profile.get("priority") == "High" and prio.get("priority") in ("Low", "Medium"):
            prio["priority"] = "High"
            prio["priority_score"] = max(int(prio.get("priority_score", 70)), 74)
            prio["sla_hours"] = 4

        rag_call = _call_mcp_tool(
            "search_knowledge_base",
            {"query": enriched_text or "vision hazard inspection", "top_k": 2},
            call_id=3,
        )
        rag_hits = (rag_call.get("result") or {}).get("matches", [])
        rag_context_text = "\n\n".join(
            f"[Source {i}: {h['title']} | {h['source_type']} | score={h['score']:.2f}]\n{h['excerpt']}"
            for i, h in enumerate(rag_hits, start=1)
        )
        matched_skills = global_skills.match_skills(enriched_text, detected_labels=labels)
        tools_called = [routing_call, prio_call, rag_call]

        active_model = model or get_gemini_model()
        key = api_key or get_api_key()
        gemini_reply = None
        llm_error: Optional[str] = None

        if key:
            from .gemini_agent import call_gemini_with_tools_detailed
            prompt = (
                f"USER MESSAGE: {message or 'Please inspect this uploaded campus maintenance image.'}\n\n"
                f"YOLO DETECTIONS (JSON):\n{json.dumps(detections, indent=2)}\n"
                f"YOLO SUMMARY: {yolo_result.get('summary')}\n\n"
                f"MCP TRIAGE TOOL OUTPUT:\n"
                f"- Department: {routing.get('department')} ({int(routing.get('confidence', 0) * 100)}%)\n"
                f"- Priority: {prio.get('priority')} (Score {prio.get('priority_score')}/100, SLA {prio.get('sla_hours')}h)\n\n"
            )
            if rag_context_text:
                prompt += f"RAG REFERENCE EXCERPTS (use only if directly relevant):\n{rag_context_text}\n\n"
            if matched_skills:
                prompt += f"ACTIVE SKILL ({matched_skills[0]['name']}):\n{matched_skills[0]['instructions']}\n"

            llm_res = call_gemini_with_tools_detailed(
                prompt=prompt,
                system_instruction=self.system_prompt,
                conversation_history=history,
                image_base64=image_base64,
                image_mime_type=image_mime_type,
                api_key=key,
                model=active_model,
                enable_tools=True,
            )
            gemini_reply = llm_res.get("reply")
            llm_error = llm_res.get("error")
            if llm_res.get("model"):
                active_model = llm_res["model"]
            tools_called.extend(llm_res.get("tool_calls") or [])

        if fault_profile:
            ticket_title = fault_profile["title"]
            user_ctx = f"\nAdditional Reporter Note: {message.strip()}" if message.strip() else ""
            ticket_desc = (
                f"{fault_profile['description']}{user_ctx}\n"
                f"[Trained YOLO11 Detection] {yolo_result.get('summary', 'Maintenance fault identified.')}"
            )
            ticket_category = fault_profile["category"]
        else:
            from .complaint_writer import compose_formal_complaint
            composed = compose_formal_complaint(
                message or f"{routing.get('department', 'Campus')} maintenance issue captured in uploaded image",
                user_profile=user_profile,
                api_key=key if not llm_error else None,
            )
            ticket_title = composed["draft"]["title"]
            ticket_desc = (
                f"{composed['draft']['description']}\n"
                f"[YOLO Vision] {yolo_result.get('summary', 'Image attached.')}"
            )
            ticket_category = composed["draft"]["category"]

        ticket_data = {
            "title": ticket_title,
            "description": ticket_desc,
            "category": ticket_category,
            "department": routing.get("department", "Hostel"),
            "priority": prio.get("priority", "Medium"),
            "priority_score": prio.get("priority_score", 50),
            "ai_confidence": routing.get("confidence", 0.7),
        }

        mcp_names = [t["tool"] for t in tools_called if t.get("transport") == "mcp-jsonrpc-2.0"]

        if gemini_reply:
            return {
                "reply": gemini_reply,
                "model": active_model,
                "llm_status": "live",
                "llm_error": None,
                "powered_by": f"Google {get_model_display_name(active_model)} + YOLO Vision",
                "type": "VISION_TRIAGE_RESPONSE",
                "can_resolve": False,
                "ticket_data": ticket_data,
                "routing": routing,
                "prioritization": prio,
                "vision": yolo_result,
                "trace": {
                    "subagent": self.name,
                    "model": active_model,
                    "llm_status": "live",
                    "skills_used": [s["name"] for s in matched_skills],
                    "tools_called": [t["tool"] for t in tools_called],
                    "mcp_calls": mcp_names,
                    "rag_citations": rag_hits,
                    "yolo_detections_count": len(detections),
                    "yolo_status": yolo_result.get("status"),
                },
            }

        # Honest structured output from YOLO + MCP triage (no fake visual claims)
        llm_status = "error" if (key and llm_error) else "unconfigured"
        det_lines = [
            f"• **{det['label']}** — {int(round(det['confidence'] * 100))}% conf (box: `{det['bbox']}`)"
            for det in detections[:6]
        ]
        det_block = "\n".join(det_lines) if det_lines else f"• _{yolo_result.get('summary', 'No detections available.')}_"

        if llm_status == "error":
            status_note = (
                f"\n\n⚠️ **Live multimodal inference (`{active_model}`) failed:** `{_sanitize_error_for_display(llm_error)}`\n"
                f"_Showing verified local YOLO and MCP triage outputs only._"
            )
            powered_by = f"GIKFix {self.name} (Gemini Error — Local YOLO/MCP Triage Only)"
        else:
            status_note = (
                f"\n\n_Live **{get_model_display_name(active_model)}** multimodal synthesis is inactive "
                f"(configure `GEMINI_API_KEY` to enable). Showing local YOLO and MCP triage outputs._"
            )
            powered_by = f"GIKFix {self.name} (Offline YOLO/MCP Triage — Target: {get_model_display_name(active_model)})"

        reply = (
            f"### 📸 Vision Triage Report (`{self.name}`)\n\n"
            f"**YOLO Object Detections ({yolo_result.get('backend', 'none')}):**\n{det_block}\n\n"
            f"**MCP Auto-Triage Assessment:**\n"
            f"• **Department:** {routing.get('department')} ({int(routing.get('confidence', 0) * 100)}% confidence)\n"
            f"• **Priority:** {prio.get('priority')} (Score: {prio.get('priority_score')}/100, SLA: {prio.get('sla_hours')}h)\n\n"
            f"Use **Auto-Submit Formal Ticket** or **Review in Form** below to dispatch this report."
            f"{status_note}"
        )
        return {
            "reply": reply,
            "model": "local-mcp-triage",
            "llm_status": llm_status,
            "llm_error": _sanitize_error_for_display(llm_error) if llm_error else None,
            "powered_by": powered_by,
            "type": "VISION_TRIAGE_RESPONSE",
            "can_resolve": False,
            "ticket_data": ticket_data,
            "routing": routing,
            "prioritization": prio,
            "vision": yolo_result,
            "trace": {
                "subagent": self.name,
                "model": "local-mcp-triage",
                "target_model": active_model,
                "llm_status": llm_status,
                "llm_error": _sanitize_error_for_display(llm_error) if llm_error else None,
                "skills_used": [s["name"] for s in matched_skills],
                "tools_called": [t["tool"] for t in tools_called],
                "mcp_calls": mcp_names,
                "rag_citations": rag_hits,
                "yolo_detections_count": len(detections),
                "yolo_status": yolo_result.get("status"),
            },
        }


class ConciergeSubAgent(BaseSubAgent):
    name = "ConciergeSubAgent"
    role = "24/7 AI Concierge — MCP tool execution, RAG retrieval, ticket lookup & dynamic guidance"


class ComplaintWriterSubAgent(BaseSubAgent):
    name = "ComplaintWriterSubAgent"
    role = "Autonomous Complaint Writer — formal drafting, NLP routing, SLA scoring & dispatch"


# Backwards-compatible aliases
TicketOpsSubAgent = ConciergeSubAgent
RAGSupportSubAgent = ConciergeSubAgent
TriageSubAgent = ComplaintWriterSubAgent


def _is_followup_not_working(text: str) -> bool:
    lower = (text or "").lower()
    phrases = (
        "not working", "it is not working", "it's not working", "still not working",
        "didn't work", "did not work", "doesn't work", "does not work",
        "still broken", "not fixed", "didn't help", "did not help", "nothing worked",
        "tried that", "still failing", "file a ticket", "submit ticket", "create ticket",
    )
    return any(p in lower for p in phrases)


def _is_self_help_confirmation(text: str) -> bool:
    """Detects brief positive resolution confirmations without negations or new fault reports."""
    lower = (text or "").strip().lower()
    if not lower or len(lower.split()) > 12:
        return False
    if _is_followup_not_working(lower):
        return False
    negations = ("not fixed", "not resolved", "not solved", "isn't working", "not working", "broken", "leak", "spark")
    if any(n in lower for n in negations):
        return False
    positives = (
        "it worked", "that worked", "fixed it", "that fixed it",
        "resolved", "solved", "working now", "thanks", "thank you",
    )
    return any(p in lower for p in positives)


def _extract_prior_issue(history: Optional[List[Dict[str, str]]], current_text: str) -> str:
    if not history:
        return current_text
    for msg in reversed(history):
        if msg.get("role") != "user":
            continue
        candidate = (msg.get("text") or "").strip()
        if not candidate or candidate.lower() == current_text.lower():
            continue
        if _is_followup_not_working(candidate) and len(candidate.split()) <= 6:
            continue
        return f"{candidate} (Follow-up: {current_text})"
    return current_text


class GIKFixOrchestrator:
    """Routes each user turn across GIKFix's 3 specialized sub-agents with MCP/RAG/LLM traces."""

    def __init__(self):
        self.vision_agent = VisionTriageSubAgent()
        self.concierge_agent = ConciergeSubAgent()
        self.writer_agent = ComplaintWriterSubAgent()
        # Backwards-compatible aliases
        self.ticket_ops_agent = self.concierge_agent
        self.rag_agent = self.concierge_agent
        self.triage_agent = self.writer_agent

    def list_subagents(self) -> List[Dict[str, str]]:
        return [
            self.vision_agent.describe(),
            self.concierge_agent.describe(),
            self.writer_agent.describe(),
        ]

    def _build_ticket_draft(
        self,
        effective_text: str,
        routing: Dict[str, Any],
        user_profile: Optional[Dict[str, Any]] = None,
        api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        from .complaint_writer import compose_formal_complaint
        composed = compose_formal_complaint(
            effective_text,
            user_profile=user_profile,
            api_key=api_key,
        )
        d = dict(composed["draft"])
        d["ai_confidence"] = routing.get("confidence")
        return d

    def run(
        self,
        message: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        api_key: Optional[str] = None,
        yolo_result: Optional[Dict[str, Any]] = None,
        image_base64: Optional[str] = None,
        image_mime_type: str = "image/png",
        model: Optional[str] = None,
        user_profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        text = (message or "").strip()
        active_model = model or get_gemini_model()

        # 1. Image upload auto-triggers VisionTriageSubAgent
        if yolo_result is not None or image_base64 is not None:
            return self.vision_agent.run(
                message=text,
                yolo_result=yolo_result or {"status": "unavailable", "detections": [], "summary": "No YOLO output."},
                image_base64=image_base64,
                image_mime_type=image_mime_type,
                history=conversation_history,
                api_key=api_key,
                model=active_model,
                user_profile=user_profile,
            )

        # 2. Pure self-help resolution confirmation ("That fixed it, thank you!")
        if _is_self_help_confirmation(text):
            return {
                "reply": (
                    "Glad that resolved your issue without needing a maintenance ticket. "
                    "Reach out anytime if another campus facility issue comes up."
                ),
                "model": active_model if (api_key or get_api_key()) else "local-mcp-triage",
                "llm_status": "not_needed",
                "llm_error": None,
                "powered_by": f"GIKFix {self.concierge_agent.name}",
                "type": "RESOLVED_SELF_HELP",
                "can_resolve": True,
                "ticket_created": False,
                "trace": {
                    "subagent": self.concierge_agent.name,
                    "model": "session-resolution",
                    "llm_status": "not_needed",
                    "skills_used": [],
                    "tools_called": [],
                    "mcp_calls": [],
                    "rag_citations": [],
                },
            }

        # 3. Detect follow-up escalation ("it is not working") and recover prior issue from history
        is_followup_escalation = _is_followup_not_working(text)
        effective_text = _extract_prior_issue(conversation_history, text) if is_followup_escalation else text

        # 4. Execute live pipeline tools via MCP JSON-RPC 2.0 (`tools/call`)
        rpc_seq = 1
        routing_call = _call_mcp_tool("classify_complaint", {"text": effective_text}, call_id=rpc_seq)
        rpc_seq += 1
        prio_call = _call_mcp_tool("prioritize_complaint", {"text": effective_text}, call_id=rpc_seq)
        rpc_seq += 1

        routing = routing_call.get("result") or {"department": "Hostel", "confidence": 0.5}
        prio = prio_call.get("result") or {"priority": "Medium", "priority_score": 50, "sla_hours": 24}
        tools_called: List[Dict[str, Any]] = [routing_call, prio_call]

        # Live SQLite ticket status inquiry
        status_info = None
        ticket_ref = None
        ticket_match = re.search(r"(?:GIK-\d{4}-\d{4}|\b\d{1,4}\b)", text, re.IGNORECASE)
        is_status_query = bool(
            ticket_match and any(w in text.lower() for w in ["status", "track", "check", "where", "ticket"])
        )
        if is_status_query and ticket_match:
            ticket_ref = ticket_match.group(0).upper()
            lookup_call = _call_mcp_tool("lookup_ticket", {"ticket_ref": ticket_ref}, call_id=rpc_seq)
            rpc_seq += 1
            tools_called.append(lookup_call)
            if (lookup_call.get("result") or {}).get("found"):
                status_info = lookup_call["result"]["ticket"]

        # Retrieve RAG chunks via MCP `search_knowledge_base` + match declarative SKILL.md SOPs
        rag_call = _call_mcp_tool("search_knowledge_base", {"query": effective_text, "top_k": 5}, call_id=rpc_seq)
        rpc_seq += 1
        tools_called.append(rag_call)
        raw_hits = (rag_call.get("result") or {}).get("matches", [])

        dept = routing.get("department")
        if dept and routing.get("confidence", 0) >= 0.60:
            dept_hits = [
                h for h in raw_hits
                if h.get("category") in (dept, "Policy", "Skill") and h.get("score", 0) >= 0.14
            ]
            rag_hits = dept_hits[:3] if dept_hits else [h for h in raw_hits if h.get("score", 0) >= 0.24][:2]
        else:
            rag_hits = [h for h in raw_hits if h.get("score", 0) >= 0.14][:3]

        # High-confidence self-help SOP chunks strictly from campus KB (never skill SOPs or low-score guesses)
        kb_rag_hits = [
            h for h in rag_hits
            if h.get("source_type") == "knowledge_base" and float(h.get("score", 0)) >= 0.20
        ]

        rag_context_text = "\n\n".join(
            f"[Source {i}: {h['title']} | {h['source_type']} | score={h['score']:.2f}]\n{h['excerpt']}"
            for i, h in enumerate(rag_hits, start=1)
        )
        matched_skills = global_skills.match_skills(effective_text)
        dept_contact = _lookup_department_contact(dept)

        # 5. Select specialized sub-agent
        is_urgent_or_escalation = (
            is_followup_escalation
            or prio.get("priority") == "Critical"
            or any(
                w in effective_text.lower()
                for w in [
                    "submit", "file a ticket", "create ticket", "water leakage", "leakage",
                    "leak", "spark", "flames", "flame", "fire", "smoke", "gas leak",
                    "burst", "flood", "worker", "technician",
                ]
            )
        )
        if status_info or is_status_query:
            selected_agent = self.concierge_agent
        elif is_urgent_or_escalation:
            selected_agent = self.writer_agent
        elif kb_rag_hits:
            selected_agent = self.concierge_agent
        else:
            selected_agent = self.writer_agent

        # 6. Live Model Inference via Gemini with multi-round MCP tool calling
        key = api_key or get_api_key()
        llm_error: Optional[str] = None

        if key:
            from .gemini_agent import SYSTEM_PROMPT, call_gemini_with_tools_detailed
            context_prompt = (
                f"Active Sub-Agent: {selected_agent.name} ({selected_agent.role})\n"
                f"User Message: \"{text}\"\n"
            )
            if is_followup_escalation and effective_text != text:
                context_prompt += f"Prior Issue Context: \"{effective_text}\"\n"
            context_prompt += (
                f"\nLIVE MCP TOOL OUTPUTS:\n"
                f"- Department Routing (`classify_complaint`): {routing.get('department')} ({int(routing.get('confidence', 0) * 100)}% confidence)\n"
                f"- Urgency & SLA (`prioritize_complaint`): {prio.get('priority')} (Score: {prio.get('priority_score')}/100, SLA: {prio.get('sla_hours')}h)\n"
            )
            if dept_contact:
                context_prompt += (
                    f"- Responsible GIKI Office (SQLite): {dept_contact['name']} ({dept_contact['contact_ext']})\n"
                )
            if status_info:
                context_prompt += (
                    f"- Live Ticket Lookup (`lookup_ticket`): Code {status_info['ticket_code']}, Status '{status_info['status']}', "
                    f"Department '{status_info['department']}', Assigned to '{status_info['assigned_worker_name'] or 'Pending Dispatch'}'\n"
                )
            elif is_status_query and ticket_ref:
                context_prompt += f"- Live Ticket Lookup (`lookup_ticket`): Ticket '{ticket_ref}' was NOT found in SQLite.\n"

            if rag_context_text:
                context_prompt += (
                    f"\nRAG RETRIEVED EXCERPTS (cite ONLY what directly answers the user's specific issue; ignore unrelated docs):\n"
                    f"{rag_context_text}\n"
                )
            else:
                context_prompt += "\nRAG RETRIEVED EXCERPTS: None matched above relevance threshold.\n"

            if matched_skills:
                context_prompt += (
                    f"\nMATCHED SKILL SOP ({matched_skills[0]['name']} — apply only where relevant):\n"
                    f"{matched_skills[0]['instructions']}\n"
                )

            llm_res = call_gemini_with_tools_detailed(
                prompt=context_prompt,
                system_instruction=SYSTEM_PROMPT,
                conversation_history=conversation_history,
                api_key=key,
                model=active_model,
                enable_tools=True,
            )
            tools_called.extend(llm_res.get("tool_calls") or [])
            used_model = llm_res.get("model") or active_model
            gemini_reply = llm_res.get("reply")
            llm_error = llm_res.get("error")

            if gemini_reply:
                needs_ticket_proposal = (not status_info and not is_status_query) and (
                    is_urgent_or_escalation or not kb_rag_hits
                )
                ticket_data = (
                    self._build_ticket_draft(effective_text, routing, user_profile=user_profile, api_key=key)
                    if needs_ticket_proposal
                    else None
                )
                mcp_names = [t["tool"] for t in tools_called if t.get("transport") == "mcp-jsonrpc-2.0"]
                return {
                    "reply": gemini_reply,
                    "model": used_model,
                    "llm_status": "live",
                    "llm_error": None,
                    "powered_by": f"Google {get_model_display_name(used_model)}",
                    "type": "GEMINI_AGENT_RESPONSE",
                    "ticket_data": ticket_data,
                    "routing": routing,
                    "prioritization": prio,
                    "can_resolve": bool(kb_rag_hits) and not is_urgent_or_escalation,
                    "trace": {
                        "subagent": selected_agent.name,
                        "model": used_model,
                        "llm_status": "live",
                        "skills_used": [s["name"] for s in matched_skills],
                        "tools_called": [t["tool"] for t in tools_called],
                        "mcp_calls": mcp_names,
                        "rag_citations": rag_hits,
                    },
                }

        # 7. Clean, Non-Masking Error or Unconfigured Fallback (ZERO hardcoded canned domain advice)
        llm_status = "error" if (key and llm_error) else "unconfigured"
        clean_error = _sanitize_error_for_display(llm_error) if llm_error else None
        mcp_names = [t["tool"] for t in tools_called if t.get("transport") == "mcp-jsonrpc-2.0"]
        trace = {
            "subagent": selected_agent.name,
            "model": "local-mcp-triage",
            "target_model": active_model,
            "llm_status": llm_status,
            "llm_error": clean_error,
            "skills_used": [s["name"] for s in matched_skills],
            "tools_called": [t["tool"] for t in tools_called],
            "mcp_calls": mcp_names,
            "rag_citations": rag_hits,
        }

        # 7a. If a configured Gemini API call FAILED, surface the error transparently — never mask with fake answers
        if llm_status == "error":
            ticket_data = None
            if not status_info and not is_status_query:
                ticket_data = self._build_ticket_draft(effective_text, routing, user_profile=user_profile, api_key=None)

            lines = [
                f"### ⚠️ Live AI Inference Unavailable (`{active_model}`)",
                "",
                f"Could not generate a dynamic AI response because the model request failed: `{clean_error}`",
                "",
            ]
            if status_info:
                lines.extend([
                    f"**Live SQLite Ticket Lookup (`{status_info['ticket_code']}`):**",
                    f"• **Title:** {status_info['title']}",
                    f"• **Department:** {status_info['department']} | **Status:** `{status_info['status']}`",
                    f"• **Assigned Technician:** {status_info['assigned_worker_name'] or 'Pending technician dispatch'}",
                    "",
                ])
            else:
                lines.extend([
                    "**Verified Local MCP Triage Telemetry:**",
                    f"• **Department (`classify_complaint`):** {routing.get('department')} ({int(routing.get('confidence', 0) * 100)}% confidence)",
                    f"• **Priority (`prioritize_complaint`):** {prio.get('priority')} (Score {prio.get('priority_score')}/100, {prio.get('sla_hours')}h SLA)",
                ])
                if dept_contact:
                    lines.append(f"• **GIKI Office:** {dept_contact['name']} ({dept_contact['contact_ext']})")
                lines.append("")
                if ticket_data:
                    lines.append("A structured ticket draft is attached below so you can still dispatch maintenance without waiting for the LLM.")

            return {
                "reply": "\n".join(lines),
                "model": "local-mcp-triage",
                "llm_status": "error",
                "llm_error": clean_error,
                "powered_by": f"GIKFix {selected_agent.name} (LLM Error — Unmasked)",
                "type": "LLM_ERROR",
                "ticket_data": ticket_data,
                "routing": routing,
                "prioritization": prio,
                "can_resolve": False,
                "trace": trace,
            }

        # 7b. Live SQLite ticket status lookup (real DB data)
        if status_info:
            reply = (
                f"### 🔍 Live Ticket Status: {status_info['ticket_code']}\n\n"
                f"• **Title:** {status_info['title']}\n"
                f"• **Department:** {status_info['department']}\n"
                f"• **Current Status:** `{status_info['status']}`\n"
                f"• **Assigned Technician:** {status_info['assigned_worker_name'] or 'Pending technician dispatch'}\n"
                f"• **Priority:** {status_info['priority']} ({status_info['priority_score']}/100)\n\n"
                f"_Retrieved live from SQLite via MCP `lookup_ticket` (`{selected_agent.name}`)._"
            )
            return {
                "reply": reply,
                "model": "local-mcp-triage",
                "llm_status": "unconfigured",
                "llm_error": None,
                "powered_by": f"GIKFix {selected_agent.name} (MCP SQLite Lookup)",
                "type": "STATUS_INQUIRY",
                "can_resolve": False,
                "trace": trace,
            }

        if is_status_query and ticket_ref:
            reply = (
                f"### 🔍 Ticket Not Found: `{ticket_ref}`\n\n"
                f"No maintenance ticket matching **{ticket_ref}** was found in SQLite via MCP `lookup_ticket`. "
                f"Double-check the ticket code (e.g., `GIK-2026-0001`) in your **Complaints** tab."
            )
            return {
                "reply": reply,
                "model": "local-mcp-triage",
                "llm_status": "unconfigured",
                "llm_error": None,
                "powered_by": f"GIKFix {selected_agent.name} (MCP SQLite Lookup)",
                "type": "STATUS_INQUIRY",
                "can_resolve": False,
                "trace": trace,
            }

        # 7c. Explicit escalation or Critical life-safety hazard -> Formal Complaint Proposal
        if is_urgent_or_escalation:
            d = self._build_ticket_draft(effective_text, routing, user_profile=user_profile, api_key=None)
            contact_line = (
                f"• **GIKI Office:** {dept_contact['name']} ({dept_contact['contact_ext']})\n"
                if dept_contact else ""
            )
            reply = (
                f"### 🚨 Formal Complaint Ready ({d['department']} • {d['priority']} Priority)\n\n"
                f"Prepared a structured maintenance ticket using MCP triage tools:\n\n"
                f"• **Formal Title:** {d['title']}\n"
                f"• **Department:** {d['department']} ({int(routing.get('confidence', 0) * 100)}% conf)\n"
                f"• **Priority & SLA:** **{d['priority']}** (Score {d['priority_score']}/100, {d['sla_hours']}h SLA)\n"
                f"{contact_line}\n"
                f"Click **⚡ Auto-Submit Formal Ticket** to dispatch immediately, or **📝 Review in Form**.\n\n"
                f"_Live {get_model_display_name(active_model)} synthesis is inactive (`GEMINI_API_KEY` not configured)._"
            )
            return {
                "reply": reply,
                "model": "local-mcp-triage",
                "llm_status": "unconfigured",
                "llm_error": None,
                "powered_by": f"GIKFix {selected_agent.name} (MCP Triage — Connect Gemini API Key for {get_model_display_name(active_model)})",
                "type": "ESCALATION_PROPOSAL",
                "ticket_data": d,
                "routing": routing,
                "prioritization": prio,
                "can_resolve": False,
                "trace": trace,
            }

        # 7d. High-confidence RAG campus SOP match -> return actual RAG retrieved excerpts with citation metadata
        if kb_rag_hits:
            top_doc_id = kb_rag_hits[0]["doc_id"]
            top_title = kb_rag_hits[0]["title"]
            top_score = kb_rag_hits[0]["score"]
            doc_chunks = [h for h in raw_hits if h.get("doc_id") == top_doc_id]
            excerpt_body = _merge_overlapping_chunks(doc_chunks)
            reply = (
                f"### 📚 Retrieved Campus SOP: {top_title}\n\n"
                f"{excerpt_body}\n\n"
                f"_Retrieved via MCP `search_knowledge_base` (TF-IDF cosine score: {top_score:.2f}). "
                f"Live {get_model_display_name(active_model)} synthesis is inactive (`GEMINI_API_KEY` not set). "
                f"If this does not solve your issue, reply 'still broken' to open a formal ticket._"
            )
            return {
                "reply": reply,
                "model": "local-rag-retriever",
                "llm_status": "unconfigured",
                "llm_error": None,
                "powered_by": f"GIKFix {selected_agent.name} (RAG Excerpt Only — No Gemini API Key)",
                "type": "TROUBLESHOOTING_GUIDE",
                "routing": routing,
                "prioritization": prio,
                "can_resolve": True,
                "trace": trace,
            }

        # 7e. No live LLM & no high-confidence self-help SOP -> Honest triage + ticket proposal (NO canned advice)
        ticket_data = self._build_ticket_draft(effective_text, routing, user_profile=user_profile, api_key=None)
        contact_line = (
            f"• **Responsible Office:** {dept_contact['name']} ({dept_contact['contact_ext']})\n"
            if dept_contact else ""
        )
        reply = (
            f"### 🛠️ Maintenance Triage Ready (Live LLM Not Configured)\n\n"
            f"No self-help campus SOP matched **\"{text}\"**, and live **{get_model_display_name(active_model)}** "
            f"response generation is currently inactive (`GEMINI_API_KEY` not configured).\n\n"
            f"**MCP Pipeline Assessment:**\n"
            f"• **Predicted Department:** {routing.get('department')} ({int(routing.get('confidence', 0) * 100)}% confidence)\n"
            f"• **Priority & SLA:** {prio.get('priority')} (Score {prio.get('priority_score')}/100, {prio.get('sla_hours')}h SLA)\n"
            f"{contact_line}\n"
            f"Because this issue likely requires hands-on maintenance, a formal ticket draft is ready below — "
            f"click **⚡ Auto-Submit Formal Ticket** or **📝 Review in Form** to dispatch it, or configure `GEMINI_API_KEY` "
            f"for dynamic AI troubleshooting."
        )
        return {
            "reply": reply,
            "model": "local-mcp-triage",
            "llm_status": "unconfigured",
            "llm_error": None,
            "powered_by": f"GIKFix {selected_agent.name} (MCP Triage Only — Configure GEMINI_API_KEY)",
            "type": "LLM_UNAVAILABLE",
            "ticket_data": ticket_data,
            "routing": routing,
            "prioritization": prio,
            "can_resolve": False,
            "trace": trace,
        }


global_orchestrator = GIKFixOrchestrator()
