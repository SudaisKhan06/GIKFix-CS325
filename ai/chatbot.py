"""
GIKFix AI Module — Campus Maintenance Self-Help SOP Corpus & Assistant Facade
Holds the 7 curated GIKI self-help SOP articles (per SRS FR-10) indexed by the
TF-IDF RAG pipeline (`ai/rag.py`).

All conversational turns sent to `ChatbotAssistant` / `chat_with_assistant`
delegate directly to the unified `GIKFixOrchestrator` pipeline (sub-agents,
MCP JSON-RPC 2.0 tool execution, RAG retrieval, declarative skills, and live
Gemini inference) instead of hardcoded keyword-template responses.
"""

from typing import Dict, List, Any, Optional

# Curated GIKI Self-Help SOP Corpus (7 SRS FR-10 articles indexed by ai/rag.py)
GIKI_KNOWLEDGE_BASE: List[Dict[str, Any]] = [
    {
        "id": "kb_wifi_eduroam",
        "category": "IT",
        "title": "GIKI Wi-Fi and Eduroam Connection Troubleshooting",
        "keywords": ["wifi", "wi-fi", "internet", "eduroam", "portal", "login", "captive", "disconnect", "slow", "network"],
        "summary": "Fix connection drops and login errors on GIK-Student and Eduroam networks.",
        "troubleshooting_steps": [
            "1. 'Forget' the network: Go to Wi-Fi settings, select 'GIK-Student' or 'eduroam', and click 'Forget Network'.",
            "2. Ensure credentials: Use your full roll number email (e.g. u2024471@giki.edu.pk) and your official portal password.",
            "3. For Eduroam: Set EAP method to 'PEAP', Phase-2 authentication to 'MSCHAPv2', and CA Certificate to 'Do not validate'.",
            "4. DNS Cache flush: On Windows, open cmd and run 'ipconfig /flushdns', or toggle Airplane mode on mobile devices for 10 seconds.",
            "5. If captive portal doesn't show: In your browser, navigate manually to '1.1.1.1' or 'portal.giki.edu.pk'."
        ],
        "can_resolve_without_ticket": True
    },
    {
        "id": "kb_power_mcb_trip",
        "category": "Electrical",
        "title": "Room Electricity Outage & MCB Breaker Reset",
        "keywords": ["trip", "tripped", "breaker", "mcb", "blackout", "no power", "socket", "light out", "kettle", "iron"],
        "summary": "Safely restore power after a room circuit breaker trips due to load limit.",
        "troubleshooting_steps": [
            "1. Unplug heavy appliances: GIKI hostel rooms have a 1000W load limit. Immediately unplug electric kettles, irons, or heaters.",
            "2. Locate the wing distribution board: Found in your hostel corridor near the central staircase.",
            "3. Identify your room breaker: Check labels for your room number. Look for the miniature circuit breaker (MCB) lever that has dropped down.",
            "4. Push lever firmly all the way DOWN, then push it all the way UP until it clicks securely into place.",
            "5. If it trips again immediately with nothing plugged in: Do NOT touch it again; this indicates a short circuit in the wiring."
        ],
        "can_resolve_without_ticket": True
    },
    {
        "id": "kb_geyser_hot_water",
        "category": "Plumbing",
        "title": "Hostel Geyser Hot Water & Pilot Burner Lighting",
        "keywords": ["geyser", "hot water", "cold water", "burner", "pilot", "gas", "shower", "boiler", "winter"],
        "summary": "Check hot water schedule and relight gas geyser pilot burner.",
        "troubleshooting_steps": [
            "1. Check GIKI Gas Schedule: Hot water is supplied between 6:00 AM - 9:30 AM and 6:00 PM - 10:30 PM.",
            "2. Inspect the pilot viewport: Look through the bottom inspection glass of the geyser on your hostel floor.",
            "3. If pilot flame is out: Turn gas knob to 'PILOT', press and hold knob down firmly for 15 seconds while pressing the red igniter button repeatedly.",
            "4. Keep knob held down for 10 seconds after flame catches, then turn knob gently to 'ON'.",
            "5. SAFETY WARNING: If you smell strong unburnt natural gas, do NOT spark igniter! Ventilate area immediately and report to Warden."
        ],
        "can_resolve_without_ticket": True
    },
    {
        "id": "kb_water_tank_supply",
        "category": "Plumbing",
        "title": "Campus Overhead Water Supply & Tank Timings",
        "keywords": ["water", "supply", "tap", "dry", "tank", "pressure", "low pressure", "empty", "overhang"],
        "summary": "Understanding campus water tank refill schedules and low pressure.",
        "troubleshooting_steps": [
            "1. Campus Pumping Times: GIKI Estate Office operates tubewell pumps in three daily cycles: 06:00-08:00, 13:00-15:00, and 18:00-20:00.",
            "2. If taps are running with air/sputtering: Wait 10-15 minutes as pressure builds during pumping cycles.",
            "3. Check adjacent taps: If only your room has low pressure, check if the aerator mesh on your basin faucet is unscrewed and cleaned of sediment.",
            "4. If the entire floor or hostel has zero water for over 2 hours during scheduled periods, an emergency bowser tanker can be dispatched via ticket."
        ],
        "can_resolve_without_ticket": True
    },
    {
        "id": "kb_lost_key_lockout",
        "category": "Hostel",
        "title": "Hostel Room Lockout & Lost Key Procedure",
        "keywords": ["key", "lock", "locked", "lost key", "lockout", "door", "handle", "caretaker", "duplicate"],
        "summary": "Procedure to regain entry into your hostel dorm room.",
        "troubleshooting_steps": [
            "1. Visit the ground floor Caretaker Office in your hostel.",
            "2. Present your GIKI Student ID card for identity verification.",
            "3. The on-duty caretaker maintains master duplicate keys for emergency room unlocking.",
            "4. If you have permanently lost your key: An official duplicate key request slip must be signed by the Assistant Warden.",
            "5. Never attempt to kick, pry, or force open the wooden door as damage fees apply."
        ],
        "can_resolve_without_ticket": True
    },
    {
        "id": "kb_ac_remote_cooling",
        "category": "Electrical",
        "title": "Air Conditioner Remote & Cooling Optimization",
        "keywords": ["ac", "air conditioner", "remote", "cooling", "warm", "filter", "compressor", "heat"],
        "summary": "Troubleshooting AC units in labs, faculty rooms, and hostel study halls.",
        "troubleshooting_steps": [
            "1. Check Mode: Ensure remote is set to 'Cool' (snowflake icon), NOT 'Fan' or 'Dry'.",
            "2. Compressor delay: GIKI split ACs feature a 3-minute compressor safety delay after power-up before blowing chilled air.",
            "3. Set temperature to 24°C: Setting lower than 22°C freezes the evaporator coils during humid monsoon weather.",
            "4. Dust filter check: Flip open front plastic panel and pull out nylon mesh filters. If coated with grey dust, rinse gently under water tap.",
            "5. If compressor does not engage after 10 minutes, electrical/gas maintenance is needed."
        ],
        "can_resolve_without_ticket": True
    },
    {
        "id": "kb_lab_printer_queue",
        "category": "IT",
        "title": "Lab Network Printer & Paper Jam Assistance",
        "keywords": ["printer", "print", "jam", "paper", "queue", "offline", "library", "assignment"],
        "summary": "Fix print queue hang-ups and paper tray jams in CS/EE labs and library.",
        "troubleshooting_steps": [
            "1. If printer says 'Paper Jam': Open rear door 1 and tray 2 gently to pull caught paper in the direction of the paper path. Never yank sideways.",
            "2. If document is stuck in queue: Cancel your print job from Windows Devices and Printers queue.",
            "3. Reload A4 paper: Ensure paper is aligned flat under the plastic guide tabs in Tray 2.",
            "4. Check quota: Log in to papercut.giki.edu.pk to verify your semester print quota balance."
        ],
        "can_resolve_without_ticket": True
    },
]


class ChatbotAssistant:
    """Thin facade delegating every message to the unified GIKFixOrchestrator."""

    def __init__(self):
        self.kb = GIKI_KNOWLEDGE_BASE

    def process_message(self, message: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Routes the message through the full orchestrator (MCP + RAG + Skills + LLM)."""
        from .subagents import global_orchestrator

        ctx = context or {}
        return global_orchestrator.run(
            message=message,
            conversation_history=ctx.get("history"),
            api_key=ctx.get("api_key"),
            user_profile=ctx.get("user_profile"),
        )


# Global chatbot singleton
global_chatbot = ChatbotAssistant()


def chat_with_assistant(message: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Convenience functional interface routed through GIKFixOrchestrator."""
    return global_chatbot.process_message(message, context)


if __name__ == "__main__":
    queries = [
        "My Wi-Fi keeps disconnecting on my laptop in hostel 8",
        "It worked, thanks!",
        "my bed is broken, what should I do?",
        "The power tripped in our room after plugging in iron, complete blackout",
        "Hot water geyser not working this cold morning in hostel 4",
        "Water pipe burst and corridor is flooded",
        "What is status of GIK-2026-0001?"
    ]
    print("=== 24/7 AI ASSISTANT PIPELINE TEST RUN ===")
    for q in queries:
        resp = chat_with_assistant(q)
        print(f"\nUser: '{q}'")
        print(f"Type: {resp['type']} | LLM Status: {resp.get('llm_status')} | SubAgent: {resp.get('trace', {}).get('subagent')}")
        print(f"Response Preview: {resp['reply'][:160]}...")
