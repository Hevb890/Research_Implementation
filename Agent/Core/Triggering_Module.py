from Agent.Core.Trace_Logger import global_trace
from google.genai import types as _types


class TriggeringModule:

    def __init__(self, htn_planner, agent, max_replan_depth: int = 3):
        self.planner          = htn_planner
        self.agent            = agent
        self.active_tasks     = set()
        self.max_replan_depth = max_replan_depth
        self.learner = getattr(htn_planner, 'learner', None)

    async def evaluate_and_trigger(self, context, origin_node):
        global_trace.add_log(
            self.agent.ID,
            "[Trigger] Reasoning to identify suitable task from LKB context"
        )

        # ── Build method summary from registered methods ───────
        method_options = []
        for task_id, method_list in self.planner.methods.items():
            for method in (method_list if isinstance(method_list, list)
                           else [method_list]):
                method_options.append({
                    "task_id":  task_id,
                    "method":   method.name,
                    "purpose":  method.sop,
                    "subtasks": method.subtasks,
                })

        if not method_options:
            global_trace.add_log(
                self.agent.ID,
                "[Trigger] No methods registered. Cannot select task."
            )
            return

        # ── Build objective summary ────────────────────────────
        obj = {}
        if hasattr(self.agent, 'comm_module') and self.agent.comm_module:
            obj = self.agent.comm_module.agent_objective

        # Strip internal keys from context before sending to Gemini
        clean_context = {
            k: v for k, v in (context if isinstance(context, dict)
                               else {}).items()
            if not str(k).startswith(("acl:", "_failed", "_error"))
            and v is not None
        }

        import json as _json
        tasks_str = "\n".join(
            f"  {i+1}. task_id={opt['task_id']} | "
            f"method={opt['method']} | purpose={opt['purpose']}"
            for i, opt in enumerate(method_options)
        )
        prompt = (
            f"You are {self.agent.ID}.\n\n"
            f"YOUR OBJECTIVE:\n"
            f"  Role: {obj.get('role', 'autonomous agent')}\n"
            f"  Goal: {obj.get('goal_summary', 'fulfil assigned tasks')}\n\n"
            f"CURRENT WORLD STATE (LKB):\n"
            f"{_json.dumps(clean_context, indent=2)}\n\n"
            f"AVAILABLE TASKS:\n"
            f"{tasks_str}\n\n"
            f"Based on your objective and the current world state, "
            f"which task_id should be activated?\n"
            f"Respond with ONLY the task_id string, nothing else.\n"
            f"Example: INITIATE_PURCHASE"
        )

        selected_task = None

        try:
            
            response = self.agent.comm_module.client.models.generate_content(
                model    = self.agent.comm_module.model_id,
                contents = prompt,
                config   = _types.GenerateContentConfig(
                    max_output_tokens = 30,
                ),
            )
            raw = response.text.strip().strip('"').strip("'")
            valid_ids = {opt["task_id"] for opt in method_options}
            if raw in valid_ids:
                selected_task = raw
            else:
                
                for vid in valid_ids:
                    if vid in raw.upper():
                        selected_task = vid
                        break

        except Exception as e:
            global_trace.add_log(
                self.agent.ID,
                f"[Trigger] Gemini task selection failed: {e} — "
                f"falling back to first registered method"
            )
        if not selected_task:
            selected_task = method_options[0]["task_id"]
            global_trace.add_log(
                self.agent.ID,
                f"[Trigger] Fallback to first method: '{selected_task}'"
            )

        global_trace.add_log(
            self.agent.ID,
            f"[Trigger] Gemini selected task: '{selected_task}' "
            f"from {len(method_options)} available methods"
        )

        await self._activate(selected_task, origin_node, replan_depth=0)


    async def _activate(self, task_id: str, origin_node, replan_depth: int = 0):
        # ── Depth guard ④ ──────────────────────────────────────
        if replan_depth > self.max_replan_depth:
            global_trace.add_log(
                self.agent.ID,
                f"Max replan depth ({self.max_replan_depth}) reached "
                f"for '{task_id}'. Stopping."
            )
            return

        # ── Concurrency guard ──────────────────────────────────
        if task_id in self.active_tasks:
            global_trace.add_log(
                self.agent.ID,
                f"Task '{task_id}' already active. Skipping duplicate trigger."
            )
            return

        try:
            self.active_tasks.add(task_id)

            depth_label = f" [replan #{replan_depth}]" if replan_depth > 0 else ""
            global_trace.add_log(
                self.agent.ID,
                f"Triggering plan for: '{task_id}'{depth_label}"
            )

        
            success = await self.planner.plan([task_id], parent_node_id=origin_node)

            if success:
                global_trace.add_log(
                    self.agent.ID,
                    f"[Trigger] '{task_id}' completed successfully."
                )
            else:
                global_trace.add_log(
                    self.agent.ID,
                    f"[Trigger] '{task_id}' failed or produced no result."
                )

        except Exception as e:
            global_trace.add_log("SYSTEM", f"Error in TriggeringModule._activate: {e}")
            import traceback
            traceback.print_exc()

        finally:
            self.active_tasks.discard(task_id)