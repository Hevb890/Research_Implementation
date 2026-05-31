"""
Communication_Module.py  —  Objective-driven inter-agent communication
                             using Gemini Function Calling

WHAT CHANGED FROM THE ORIGINAL AND WHY
════════════════════════════════════════

ORIGINAL DESIGN (two problems):
  1. generate_message()   → Gemini writes a free-text CFP string
  2. interpret_incoming() → Gemini + RAG retrieves a task by text similarity.
     Agent A encoded the task name in the message.
     Agent B matched it by text. This is instruction-following, not negotiation.

THIS DESIGN (two fixes):
  1. build_situation_message()
     Agent A describes its SITUATION and NEED.
     No task name. No instruction. Pure context.

  2. evaluate_situation_with_tools()
     Uses Gemini FUNCTION CALLING (types.Tool + FunctionDeclaration).
     Agent B receives the situation, reasons against its declared OBJECTIVE,
     and Gemini autonomously selects which tool (operator) to invoke.

     The key difference from the original:
       Original: "Execute RESERVE_STOCK for product 42"
                  → RAG matches "RESERVE_STOCK" by text similarity
       New:      "I have a confirmed buyer for product 42 at $737.
                  Need: inventory commitment."
                  → Gemini reasons from objective + tool descriptions
                  → Selects RESERVE_STOCK (or PROCESS_ORDER) autonomously

TWO-LEVEL TOOL REGISTRY
════════════════════════
  Compound tools (from Methods) — describe full GOAL pipelines
    e.g. PROCESS_ORDER: "Handle complete order fulfilment end-to-end"
  Primitive tools (from Operators) — describe single STEPS
    e.g. RESERVE_STOCK: "Reserve inventory for a specific product"

  Gemini selects at the appropriate granularity based on:
    - The incoming situation context
    - This agent's declared objective (system_instruction)
    - Each tool's description

  _resolve_task_id() returns (task_id, task_level):
    "compound"  → _activate() decomposes via HTN Methods
    "primitive" → _activate() executes directly

GEMINI FUNCTION CALLING SDK PATTERN
══════════════════════════════════════
  tools  = types.Tool(function_declarations=[...FunctionDeclaration...])
  config = types.GenerateContentConfig(
               system_instruction = ...,
               tools              = [tools],
               tool_config        = types.ToolConfig(
                   function_calling_config = types.FunctionCallingConfig(
                       mode = "AUTO"   # AUTO: more compatible; prompt instructs tool preference
                   )
               ),
           )
  response = client.models.generate_content(model=..., contents=..., config=config)
  for part in response.candidates[0].content.parts:
      if part.function_call:
          name = part.function_call.name
          args = dict(part.function_call.args)

THEORETICAL GROUNDING
══════════════════════
  FIPA ACL / Speech Act Theory: FIPA SC00029H Contract Net Protocol
  BDI Architecture: Sardina et al. 2006 AAMAS; de Silva 2018 arXiv:1806.02127
  Gemini Function Calling: google.ai.dev/gemini-api/docs/function-calling
  Agent2Agent Protocol: google.github.io/A2A (Linux Foundation 2025)
"""

import datetime
import json
import time
from typing import Optional

from google import genai
from google.genai import types


class CommunicationModule:
    """
    Objective-driven communication module using Gemini function calling.

    Each agent that uses this module must declare:
      objective        : dict  — BDI desire component
      tool_schemas     : list  — primitive Operator function declarations
      compound_schemas : list  — compound Method function declarations
    """

    def __init__(self, api_key: str, model_id: str = "gemini-2.5-flash"):
        self.client   = genai.Client(api_key=api_key)
        self.model_id = model_id
        self.threads          = {}   # thread_key → [message, ...]
        self.negotation_count = {}   # thread_key → int

        # Set by set_agent_context()
        self.agent_objective   = {}
        self.tool_schemas      = []   # merged list (primitive + compound)
        self._compound_schemas = {}   # task_id → schema dict
        self._primitive_schemas= {}   # task_id → schema dict

    # ── Context wiring ─────────────────────────────────────────────────

    def set_agent_context(
        self,
        objective:        dict,
        tool_schemas:     list,           # Operator schemas (primitive)
        compound_schemas: list = None,    # Method schemas  (compound)
    ):
        """
        Called once from Agent.__init__.
        Stores separate registries for compound and primitive tools.
        Compound schemas take precedence on name collision.
        """
        self.agent_objective = objective

        self._primitive_schemas = {
            s["name"]: s
            for s in (tool_schemas or [])
            if s and s.get("name")
        }
        self._compound_schemas = {
            s["name"]: s
            for s in (compound_schemas or [])
            if s and s.get("name")
        }

        # Merged: compound overrides primitive for same name
        merged = {**self._primitive_schemas, **self._compound_schemas}
        self.tool_schemas = list(merged.values())

    # ── Negotiation counter ────────────────────────────────────────────

    def update_counter(self, thread_id):
        self.negotation_count[thread_id] = (
            self.negotation_count.get(thread_id, 0) + 1
        )
        return self.negotation_count[thread_id]

    def _get_thread_key(self, sender: str, receiver: str) -> tuple:
        return tuple(sorted([sender, receiver]))

    # ══════════════════════════════════════════════════════════════════
    # SENDER SIDE — build_situation_message
    # Replaces: generate_message()
    # ══════════════════════════════════════════════════════════════════

    def build_situation_message(
        self,
        sender_id:    str,
        receiver_id:  str,
        performative: str,
        lkb_state:    dict,
        need:         str,
    ) -> dict:
        """
        Build a structured situation message.
        No task name transmitted — only situation + need.

        Uses Gemini generate_content (no function calling here — just
        natural language wrapping of the structured situation payload
        for the trace log).
        """
        thread_key    = self._get_thread_key(sender_id, receiver_id)
        current_round = self.update_counter(thread_key)
        history       = self.threads.get(thread_key, [])

        # Strip internal keys from LKB before sharing
        shareable = {
            k: v for k, v in lkb_state.items()
            if not any(k.startswith(p) for p in
                       ["acl:", "_failed", "_error", "current_high_level"])
        }

        situation = {
            "initiating_agent": sender_id,
            "objective_summary":self.agent_objective.get("goal_summary", ""),
            "context":          shareable,
            "need":             need,
            "performative":     performative,
            "round":            current_round,
            "constraints":      self.agent_objective.get("constraints", {}),
        }

        # Natural language wrapper for trace log
        nl_text = self._generate_nl_wrapper(sender_id, receiver_id,
                                             situation, history)

        packet = {
            "sender":      sender_id,
            "receiver":    receiver_id,
            "performative":performative,
            "situation":   situation,
            "text":        nl_text,
            "timestamp":   datetime.datetime.now().isoformat(),
        }

        if thread_key not in self.threads:
            self.threads[thread_key] = []
        self.threads[thread_key].append(packet)
        return packet

    def _generate_nl_wrapper(self, sender_id, receiver_id,
                              situation, history) -> str:
        """Generate a human-readable description for the trace log."""
        recent = history[-2:] if history else []
        prompt = (
            f"You are {sender_id} communicating with {receiver_id}.\n"
            f"Describe this situation professionally in 2 sentences:\n"
            f"{json.dumps(situation, indent=2)}\n"
            f"Recent exchanges: {recent}\n"
            f"Do NOT mention internal task IDs or system names."
        )
        try:
            response = self.client.models.generate_content(
                model    = self.model_id,
                contents = prompt,
                config   = types.GenerateContentConfig(max_output_tokens=120),
            )
            return response.text.strip()
        except Exception:
            return f"{sender_id} → {receiver_id}: {situation['need']}"

    # ══════════════════════════════════════════════════════════════════
    # RECEIVER SIDE — evaluate_situation_with_tools
    # Replaces: interpret_incoming()
    # ══════════════════════════════════════════════════════════════════

    def evaluate_situation_with_tools(
        self,
        receiver_id:     str,
        incoming_packet: dict,
        local_lkb:       dict,
    ) -> dict:
        """
        Agent B autonomously identifies the right action using
        Gemini function calling against its declared objective.

        GEMINI FUNCTION CALLING PATTERN:
          - system_instruction = agent's objective declaration (BDI desire)
          - tools              = all operator + method tool schemas
          - tool_config mode   = "ANY" → Gemini must call a function
          - response parsing   = iterate parts, find part.function_call

        No RAG. No task name lookup. Gemini reasons:
          "Given MY objective + MY available tools → which fits THIS situation?"
        """
        sender_id  = incoming_packet.get("sender", "UNKNOWN")
        situation  = incoming_packet.get("situation", {})
        thread_key = self._get_thread_key(sender_id, receiver_id)
        history    = self.threads.get(thread_key, [])
        round_num  = self.negotation_count.get(thread_key, 0)

        # ── 1. Build function declarations for all tools ───────────────
        all_declarations = self._build_function_declarations(round_num)

        gemini_tools = types.Tool(function_declarations=all_declarations)

        # ── 2. System instruction = this agent's objective ─────────────
        system_instruction = self._build_objective_system_prompt(
            receiver_id, local_lkb, round_num
        )

        # ── 3. User content = incoming situation ───────────────────────
        user_content = (
            f"You have received this situation from {sender_id}:\n\n"
            f"{json.dumps(situation, indent=2)}\n\n"
            f"Conversation history (last 3 exchanges):\n"
            f"{self._format_history(history[-3:])}\n\n"
            f"Based on your objective and the situation above:\n"
            f"YOU MUST call one of the provided tools. Do not respond with text only.\n"
            f"- Call the tool that best addresses this situation.\n"
            f"- Call 'counter_proposal' to negotiate different terms.\n"
            f"- Call 'reject' if this conflicts with your objective.\n"
            f"IMPORTANT: Always respond by calling a tool, never with plain text."
        )

        # ── 4. Gemini function calling call ────────────────────────────
        for attempt in range(3):
            try:
                config = types.GenerateContentConfig(
                    system_instruction = system_instruction,
                    tools              = [gemini_tools],
                    tool_config        = types.ToolConfig(
                        function_calling_config =
                            types.FunctionCallingConfig(
                                mode = "AUTO"  # AUTO: Gemini decides; prompt strongly requests a tool call
                            )
                    ),
                )

                response = self.client.models.generate_content(
                    model    = self.model_id,
                    contents = user_content,
                    config   = config,
                )

                return self._parse_gemini_function_call(
                    response, receiver_id, sender_id, thread_key
                )

            except Exception as e:
                if "503" in str(e) and attempt < 2:
                    time.sleep(6)
                    continue
                # Graceful fallback
                return {
                    "decision":        "REJECT",
                    "reason":          f"Communication error: {e}",
                    "htn_task_id":     None,
                    "task_level":      None,
                    "counter_proposal":None,
                    "tool_call_args":  None,
                }

    # ── Gemini response parser ─────────────────────────────────────────

    def _parse_gemini_function_call(
        self, response, receiver_id, sender_id, thread_key
    ) -> dict:
        """
        Parse Gemini's function call response robustly.

        THREE ways Gemini can return a function call:
          1. response.function_calls       — shortcut list (preferred)
          2. response.candidates[0].content.parts — iterate for function_call
          3. candidates empty / blocked   — safety filter or finish_reason issue

        Common causes of empty candidates:
          - Safety filter blocked the prompt
          - finish_reason = "MAX_TOKENS" with mode=ANY
          - Model does not support tool_config mode=ANY (use AUTO instead)
          - system_instruction too long
        """
        # ── Path 1: response.function_calls shortcut ──────────────────
        # Newer SDK versions expose this directly
        try:
            fcs = response.function_calls
            if fcs:
                fn_call = fcs[0]
                return self._dispatch_function_call(
                    fn_call.name,
                    dict(fn_call.args) if fn_call.args else {},
                    receiver_id, sender_id, thread_key
                )
        except AttributeError:
            pass  # older SDK — fall through to Path 2

        # ── Path 2: iterate candidates[0].content.parts ───────────────
        try:
            candidate = response.candidates[0]

            # Log finish_reason for debugging
            finish_reason = getattr(candidate, "finish_reason", None)
            if finish_reason and str(finish_reason) not in ("1", "STOP"):
                self._log_thread(
                    thread_key, receiver_id, sender_id,
                    "GEMINI_FINISH_REASON",
                    f"finish_reason={finish_reason} — may explain empty response"
                )

            parts = candidate.content.parts if candidate.content else []
            fn_call = None
            text    = ""

            for part in parts:
                if hasattr(part, "function_call") and part.function_call:
                    if part.function_call.name:   # guard against empty name
                        fn_call = part.function_call
                        break
                if hasattr(part, "text") and part.text:
                    text = part.text

            if fn_call:
                args = {}
                try:
                    args = dict(fn_call.args) if fn_call.args else {}
                except Exception:
                    pass
                return self._dispatch_function_call(
                    fn_call.name, args, receiver_id, sender_id, thread_key
                )

            # Parts exist but no function call — Gemini returned text
            self._log_thread(thread_key, receiver_id, sender_id,
                             "NO_FUNCTION_CALL",
                             f"text_response='{text[:200]}' finish={finish_reason}")
            return {
                "decision":        "REJECT",
                "reason":          text or f"No function call (finish_reason={finish_reason})",
                "htn_task_id":     None,
                "task_level":      None,
                "counter_proposal":None,
                "tool_call_args":  None,
            }

        except (AttributeError, IndexError) as e:
            # candidates list is empty — safety block or API issue
            self._log_thread(thread_key, receiver_id, sender_id,
                             "EMPTY_CANDIDATES", str(e))
            return {
                "decision":        "REJECT",
                "reason":          f"No candidates returned ({e}). "
                                   f"Check safety filters or reduce prompt length.",
                "htn_task_id":     None,
                "task_level":      None,
                "counter_proposal":None,
                "tool_call_args":  None,
            }

    def _dispatch_function_call(
        self, tool_name, args, receiver_id, sender_id, thread_key
    ) -> dict:
        """Route a resolved function call to COUNTER, REJECT, or EXECUTE."""

        # ── COUNTER ────────────────────────────────────────────────────
        if tool_name == "counter_proposal":
            self._log_thread(thread_key, receiver_id, sender_id,
                             "COUNTER", f"Counter: {args}")
            return {
                "decision":        "COUNTER",
                "reason":          args.get("reason", "Negotiation required"),
                "htn_task_id":     None,
                "task_level":      None,
                "counter_proposal":args,
                "tool_call_args":  args,
            }

        # ── REJECT ─────────────────────────────────────────────────────
        if tool_name == "reject":
            self._log_thread(thread_key, receiver_id, sender_id,
                             "REJECT", args.get("reason", "Rejected"))
            return {
                "decision":        "REJECT",
                "reason":          args.get("reason", "Request rejected"),
                "htn_task_id":     None,
                "task_level":      None,
                "counter_proposal":None,
                "tool_call_args":  args,
            }

        # ── EXECUTE ────────────────────────────────────────────────────
        task_id, task_level = self._resolve_task_id(tool_name)
        self._log_thread(
            thread_key, receiver_id, sender_id,
            "EXECUTE",
            f"Gemini called '{tool_name}' → task={task_id} [{task_level}] "
            f"args={args}"
        )
        return {
            "decision":        "EXECUTE",
            "reason":          (
                f"Situation aligns with objective — "
                f"Gemini selected '{tool_name}' [{task_level}]"
            ),
            "htn_task_id":     task_id,
            "task_level":      task_level,
            "counter_proposal":None,
            "tool_call_args":  args,
        }

    # ── FunctionDeclaration builder ────────────────────────────────────

    def _build_function_declarations(self, round_num: int) -> list:
        """
        Build FunctionDeclaration objects from tool_schemas.

        The google-genai SDK accepts parameters_json_schema as a raw
        dict directly — the same format Operator.tool_schema already
        produces. No type conversion or types.Schema wrapping needed.

        Pattern (from official SDK docs):
            types.FunctionDeclaration(
                name                  = "tool_name",
                description           = "what this tool does",
                parameters_json_schema = schema["parameters"],  # raw dict
            )

        Reference: googleapis.github.io/python-genai — FunctionDeclaration
        """
        declarations = []

        for schema in self.tool_schemas:
            if not schema or not schema.get("name"):
                continue
            try:
                fd = types.FunctionDeclaration(
                    name                   = schema["name"],
                    description            = schema.get("description", ""),
                    parameters_json_schema = schema.get("parameters", {}),
                )
                declarations.append(fd)
            except Exception:
                continue

        declarations.append(self._counter_declaration(round_num))
        declarations.append(self._reject_declaration())
        return declarations

    def _counter_declaration(self, round_num: int) -> types.FunctionDeclaration:
        counter_desc = (
            "Use when you can partially address the situation but need "
            "different terms — different price, quantity, timeline, or "
            "conditions. Do not use if you intend to fully execute or reject."
        )
        if round_num >= 3:
            counter_desc = (
                "DISABLED — round 3+ reached. "
                "Use 'reject' if terms are unacceptable. "
                "Do NOT call this function."
            )
        return types.FunctionDeclaration(
            name                   = "counter_proposal",
            description            = counter_desc,
            parameters_json_schema = {
                "type": "object",
                "properties": {
                    "reason":               {"type": "string",
                                             "description": "Why you are countering"},
                    "proposed_price":       {"type": "number",
                                             "description": "Counter price if applicable"},
                    "proposed_terms":       {"type": "string",
                                             "description": "Alternative terms you propose"},
                    "constraints_violated": {"type": "string",
                                             "description": "Which objective constraints were violated"},
                },
                "required": ["reason"],
            },
        )

    def _reject_declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(
            name                   = "reject",
            description            = (
                "Use when the situation fundamentally conflicts with your "
                "objective constraints and no counter-proposal is possible."
            ),
            parameters_json_schema = {
                "type": "object",
                "properties": {
                    "reason": {"type": "string",
                               "description": "Why this conflicts with your objective"},
                    "objective_constraint_violated": {
                        "type": "string",
                        "description": "The specific constraint that makes this impossible"
                    },
                },
                "required": ["reason"],
            },
        )

    # ── System prompt builder ──────────────────────────────────────────

    def _build_objective_system_prompt(
        self, agent_id: str, lkb: dict, round_num: int
    ) -> str:
        """
        BDI 'desire' component as Gemini system instruction.
        The LLM uses this to reason about goal alignment,
        not text similarity to task names.
        """
        obj = self.agent_objective
        clean_lkb = {
            k: v for k, v in lkb.items()
            if not str(k).startswith("acl:")
        }
        round_note = (
            "\nCRITICAL: Round 3+ — you may only EXECUTE or REJECT. "
            "Do NOT call counter_proposal."
            if round_num >= 3 else ""
        )
        return (
            f"You are {agent_id}, an autonomous agent in a multi-agent "
            f"supply chain system.\n\n"
            f"YOUR OBJECTIVE:\n"
            f"  Role:        {obj.get('role', 'autonomous agent')}\n"
            f"  Goal:        {obj.get('goal_summary', 'fulfil assigned tasks')}\n"
            f"  Constraints: {json.dumps(obj.get('constraints', {}))}\n"
            f"  Priorities:  {obj.get('priorities', [])}\n\n"
            f"YOUR CURRENT BELIEFS (LKB):\n"
            f"{json.dumps(clean_lkb, indent=2)}\n\n"
            f"DECISION RULES:\n"
            f"  - Call an operator tool ONLY if the situation aligns with "
            f"your objective AND your LKB constraints allow it.\n"
            f"  - Call counter_proposal if you can partially help but need "
            f"different terms.\n"
            f"  - Call reject if the situation conflicts with your objective.\n"
            f"  - Reason from your objective — never name internal HTN task "
            f"IDs."
            f"{round_note}"
        )

    # ── Two-level resolver ─────────────────────────────────────────────

    def _resolve_task_id(self, tool_name: str) -> tuple:
        """
        Returns (task_id, task_level):
          "compound"  → HTN planner decomposes via Methods
          "primitive" → TriggeringModule executes directly
        Checks compound first (safer to over-decompose).
        """
        for name in self._compound_schemas:
            if name.lower() == tool_name.lower():
                return self._compound_schemas[name]["name"], "compound"
        for name in self._primitive_schemas:
            if name.lower() == tool_name.lower():
                return self._primitive_schemas[name]["name"], "primitive"
        return tool_name.upper(), "compound"   # unknown → treat as compound

    # ── Utilities ──────────────────────────────────────────────────────

    def _format_history(self, history: list) -> str:
        if not history:
            return "No previous exchanges."
        return "\n".join(
            f"{m.get('sender','?')} [{m.get('performative','?')}]: "
            f"{str(m.get('text',''))[:100]}"
            for m in history
        )

    def _log_thread(self, thread_key, sender, receiver, performative, text):
        if thread_key not in self.threads:
            self.threads[thread_key] = []
        self.threads[thread_key].append({
            "sender":      sender,
            "receiver":    receiver,
            "performative":performative,
            "text":        str(text)[:300],
            "timestamp":   datetime.datetime.now().isoformat(),
        })

    # ── Backward compatibility shims ───────────────────────────────────

    def generate_message(self, sender_id, reciever_id, performative,
                         content, constraints):
        """Backward compat — calls build_situation_message."""
        try:
            lkb_state = (json.loads(constraints)
                         if isinstance(constraints, str)
                         else dict(constraints))
        except Exception:
            lkb_state = {"raw": str(constraints)}
        return self.build_situation_message(
            sender_id    = sender_id,
            receiver_id  = reciever_id,
            performative = performative,
            lkb_state    = lkb_state,
            need         = content,
        )

    def interpret_incoming(self, reciever_id, incoming_message,
                           local_lkb, agent_collection=None):
        """Backward compat — calls evaluate_situation_with_tools."""
        return self.evaluate_situation_with_tools(
            receiver_id     = reciever_id,
            incoming_packet = incoming_message,
            local_lkb       = local_lkb,
        )