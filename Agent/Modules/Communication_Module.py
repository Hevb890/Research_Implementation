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
import re
import time
from typing import Optional

from google import genai
from google.genai import types
from Agent.Core.Trace_Logger import global_trace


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
        self.threads          = {}   
        self.negotation_count = {}   
        self.agent_objective   = {}
        self.tool_schemas      = []   
        self._compound_schemas = {}   
        self._primitive_schemas= {}   

    # ── Context wiring ─────────────────────────────────────────────────

    def set_agent_context(
        self,
        objective:        dict,
        tool_schemas:     list,           
        compound_schemas: list = None,    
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
        global_trace.add_log(sender_id,f"sender: {sender_id} , reciever: {receiver_id}, message: {nl_text}")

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
                config   = types.GenerateContentConfig(),
            )
            return response.text.strip()
        except Exception:
            # NL wrapper is non-critical — fall back to plain text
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
        Two-phase evaluation matching FIPA ACL speech act semantics.

        PHASE 1 — DECISION (natural language, no tools)
        ─────────────────────────────────────────────────
        Gemini reads the situation and the agent's objective and
        decides: EXECUTE, COUNTER, or REJECT.

        COUNTER and REJECT are communicative acts — their meaning is
        in the language. No function is called. Gemini returns a
        natural language reason/proposal that is sent back to the
        initiating agent as a PROPOSE or REFUSE performative.

        PHASE 2 — TOOL SELECTION (function calling, only if EXECUTE)
        ─────────────────────────────────────────────────────────────
        Only when Phase 1 returns EXECUTE does Gemini call a tool.
        The tool selection identifies WHICH operator or compound task
        to invoke — this is the structured commitment that triggers
        a real state change.

        This matches FIPA ACL:
          PROPOSE  → natural language counter-proposal
          REFUSE   → natural language rejection with reason
          INFORM   → structured tool call (execution result)

        Reference: FIPA SC00029H Contract Net Interaction Protocol
        """
        sender_id  = incoming_packet.get("sender", "UNKNOWN")
        situation  = incoming_packet.get("situation", {})
        thread_key = self._get_thread_key(sender_id, receiver_id)
        history    = self.threads.get(thread_key, [])
        round_num  = self.negotation_count.get(thread_key, 0)

        system_instruction = self._build_objective_system_prompt(
            receiver_id, local_lkb, round_num
        )

        # ── PHASE 1: Natural language decision ────────────────────────
        # Build a readable summary of available tools so the agent
        # knows what it can actually do before deciding EXECUTE/COUNTER/REJECT
        compound_tools  = [
            f"  - {name}: {s.get('description','')[:80]}"
            for name, s in self._compound_schemas.items()
        ]
        primitive_tools = [
            f"  - {name}: {s.get('description','')[:80]}"
            for name, s in self._primitive_schemas.items()
            if name not in ("counter_proposal", "reject")
        ]
        tools_summary = ""
        if compound_tools:
            tools_summary += "Goal-level capabilities (full pipelines):\n"
            tools_summary += "\n".join(compound_tools) + "\n"
        if primitive_tools:
            tools_summary += "Step-level capabilities (single actions):\n"
            tools_summary += "\n".join(primitive_tools)

        decision_prompt = (
            f"You have received this situation from {sender_id}:\n\n"
            f"{json.dumps(situation, indent=2)}\n\n"
            f"Conversation history (last 3):\n"
            f"{self._format_history(history[-3:])}\n\n"
            f"YOUR AVAILABLE CAPABILITIES:\n"
            f"{tools_summary}\n\n"
            f"Based on your objective AND your available capabilities above, "
            f"respond with ONLY a valid JSON object in this exact format:\n"
            f"{{\n"
            f'  "decision": "EXECUTE",\n'
            f'  "reason": "your explanation here",\n'
            f'  "counter_proposal": null\n'
            f"}}\n"
            f"Replace EXECUTE with COUNTER or REJECT if appropriate.\n"
            f"Replace null with your counter proposal text if decision is COUNTER.\n"
            f"EXECUTE  = you can fully address this need using one of your capabilities.\n"
            f"COUNTER  = you can partially help but need different terms.\n"
            f"REJECT   = this conflicts with your objective constraints and out of your context.\n"
            f"IMPORTANT: Return ONLY the JSON. No extra text. No | characters. No markdown."
        )

        decision     = "REJECT"
        reason       = "Decision phase failed"
        counter_text = None

        for attempt in range(3):
            try:
                phase1_response = self.client.models.generate_content(
                    model    = self.model_id,
                    contents = decision_prompt,
                    config   = types.GenerateContentConfig(
                        system_instruction = system_instruction,
                        max_output_tokens  = 600,
                    ),
                )
                raw    = phase1_response.text.strip()
                parsed = self._extract_json(raw)
                decision     = parsed.get("decision", "REJECT").upper()
                reason       = parsed.get("reason", "")
                counter_text = parsed.get("counter_proposal")
                break
            except Exception as e:
                err = str(e)
                if attempt < 2 and ("503" in err or "429" in err or "UNAVAILABLE" in err):
                    wait = 10 * (attempt + 1)   # 10s, 20s
                    time.sleep(wait)
                    continue
                reason = f"Phase 1 error: {e}"

        # ── COUNTER: return natural language proposal ──────────────────
        if decision == "COUNTER":
            self._log_thread(thread_key, receiver_id, sender_id,
                             "COUNTER", f"[NL] {counter_text or reason}")
            
            global_trace.add_log(sender_id, f"sender: {sender_id} , reciever: {receiver_id} , counter_reason: {reason} , counter_text: {counter_text}")
            return {
                "decision":        "COUNTER",
                "reason":          reason,
                "htn_task_id":     None,
                "task_level":      None,
                "counter_proposal":{"proposed_terms": counter_text, "reason": reason},
                "tool_call_args":  None,
            }
        


        # ── REJECT: return natural language rejection ──────────────────
        if decision != "EXECUTE":
            self._log_thread(thread_key, receiver_id, sender_id,
                             "REJECT", f"[NL] {reason}")
            
            global_trace.add_log(sender_id, f"REJCTED -> reason - {reason}")
            return {
                "decision":        "REJECT",
                "reason":          reason,
                "htn_task_id":     None,
                "task_level":      None,
                "counter_proposal":None,
                "tool_call_args":  None,
            }

        # ── PHASE 2: Tool selection (only for EXECUTE) ─────────────────
        # Now that Gemini has decided to execute, use function calling
        # to identify WHICH operator or compound task to invoke.
        tool_prompt = (
            f"You decided to EXECUTE for this situation from {sender_id}:\n"
            f"{json.dumps(situation, indent=2)}\n\n"
            f"Your reason: {reason}\n\n"
            f"Now call the specific tool that handles this commitment."
        )

        all_declarations = self._build_function_declarations(round_num)
        # Remove counter_proposal and reject — decision already made
        all_declarations = [
            d for d in all_declarations
            if d.name not in ("counter_proposal", "reject")
        ]
        gemini_tools = types.Tool(function_declarations=all_declarations)

        for attempt in range(3):
            try:
                config = types.GenerateContentConfig(
                    system_instruction = system_instruction,
                    tools              = [gemini_tools],
                    tool_config        = types.ToolConfig(
                        function_calling_config =
                            types.FunctionCallingConfig(mode="AUTO")
                    ),
                )
                response = self.client.models.generate_content(
                    model    = self.model_id,
                    contents = tool_prompt,
                    config   = config,
                )
                result = self._parse_gemini_function_call(
                    response, receiver_id, sender_id, thread_key
                )
                # Preserve the Phase 1 natural language reason
                result["reason"] = reason

                # If Phase 2 returned no task_id (AUTO mode didn't fire a
                # function call), fall back to the first compound schema —
                # Phase 1 already confirmed EXECUTE is appropriate.
                if result.get("decision") == "EXECUTE" and not result.get("htn_task_id"):
                    if self._compound_schemas:
                        fallback_task = next(iter(self._compound_schemas))
                        result["htn_task_id"] = fallback_task
                        result["task_level"]  = "compound"
                    elif self._primitive_schemas:
                        fallback_task = next(iter(self._primitive_schemas))
                        result["htn_task_id"] = fallback_task
                        result["task_level"]  = "primitive"

                return result

            except Exception as e:
                err = str(e)
                if attempt < 2 and ("503" in err or "429" in err or "UNAVAILABLE" in err):
                    wait = 10 * (attempt + 1)
                    time.sleep(wait)
                    continue
                # Phase 2 failed but Phase 1 said EXECUTE —
                # fall back to the compound task from subscription
                self._log_thread(thread_key, receiver_id, sender_id,
                                 "PHASE2_ERROR", str(e))
                # Best effort: return EXECUTE with no specific tool
                return {
                    "decision":        "EXECUTE",
                    "reason":          reason,
                    "htn_task_id":     None,
                    "task_level":      "compound",
                    "counter_proposal":None,
                    "tool_call_args":  None,
                }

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

    def _extract_json(self, raw: str) -> dict:
        """
        Robustly extract a JSON object from Gemini text response.

        Handles:
          1. Markdown fences  — ```json ... ```
          2. Extra text       — preamble/postamble around the JSON block
          3. Trailing commas  — {"key": "val",}
          4. Single quotes    — {'key': 'val'} instead of {"key": "val"}
          5. Python literals  — None/True/False → null/true/false
        """
        raw = raw.strip()

        # 1. Strip markdown fences
        if "```" in raw:
            for part in raw.split("```"):
                part = part.strip()
                if part.startswith("json"):
                    part = part[4:].strip()
                if part.startswith("{"):
                    raw = part
                    break

        # 2. Extract first { ... } block
        brace_start = raw.find("{")
        brace_end   = raw.rfind("}") + 1
        if brace_start != -1 and brace_end > brace_start:
            raw = raw[brace_start:brace_end]

        # 3. Fix trailing commas before } or ]
        raw = re.sub(r",\s*([}\]])", r"\1", raw)

        # 4. Fix single-quoted keys and values
        raw = re.sub(r"'([^']+)'\s*:", r'"\1":', raw)
        raw = re.sub(r":\s*'([^']*)'",  r': "\1"', raw)

        # 5. Python literals to JSON
        raw = raw.replace("None", "null")
        raw = raw.replace("True", "true")
        raw = raw.replace("False", "false")

        # 6. Attempt to parse — if truncated, try to salvage
        try:
            return json.loads(raw.strip())
        except json.JSONDecodeError:
            # Truncation recovery: close any open string then close the object
            # e.g. {"decision": "EXECUTE", "reason": "I can handle
            # becomes {"decision": "EXECUTE", "reason": "I can handle"}
            salvaged = raw.strip()
            # Count unmatched quotes to detect open string
            # Simple heuristic: if odd number of " after stripping escaped ones
            clean = salvaged.replace('\\"', '')
            open_string = clean.count('"') % 2 != 0
            if open_string:
                salvaged = salvaged + '"'
            # Remove trailing comma if present
            salvaged = re.sub(r",\s*$", "", salvaged.rstrip())
            # Close the object
            if not salvaged.endswith("}"):
                salvaged = salvaged + "}"
            return json.loads(salvaged)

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