from Agent.Core.Trace_Logger import global_trace


class Observer:
    """
    DEFECTS FIXED FROM UPLOADED VERSION
    ═════════════════════════════════════
    D1  subscribe() if-condition was inverted:
          if var_name in self.subscriptions  ← only ran when key EXISTED
        Fix: remove the condition entirely — always store.

    D2  subscribe() called self.subscriptions.append(var_name):
        self.subscriptions is a dict — dicts have no .append().
        This raised AttributeError on every subscribe() call.
        Fix: self.subscriptions[var_name] = (task_id, priority)

    D3  subscribe() accepted only var_name — task_id was never stored.
        on_update_received reads self.subscriptions[var_name] expecting
        a task_id string. Without task_id the recovery replan path
        (replan_depth > 0) always routes to the wrong task.
        Fix: subscribe(self, var_name, task_id, priority=10)

    D4  _build_context read self.lkb._params but LocalKnowledgeBase
        stores state in self.state, not self._params → always returned {}.
        Fix: try self.lkb.state first, then _params, then get_all().
    """

    def __init__(self, agent_id, triggering_module, lkb, conditional_function):
        self.agent_id             = agent_id
        self.triggering_module    = triggering_module
        self.lkb                  = lkb
        self.conditional_function = conditional_function
        self.subscriptions        = {}   # var_name → (task_id, priority)

    # ──────────────────────────────────────────────────────────
    # MAIN ENTRY POINT
    # ──────────────────────────────────────────────────────────

    async def on_update_received(self, var_name, new_value, replan_depth: int = 0):
        """
        React to a variable change in the LKB.

        Called by:
          - External environment (sensor, API, user input) → depth=0
          - TriggeringModule._execute_plan on operator failure → depth=N+1

        depth=0  → routes to evaluate_and_trigger() — RAG selects task
        depth>0  → routes to _activate() directly — task known from subscription
        """
        # 1. Write to LKB
        self.lkb.update_param(var_name, new_value)

        # 2. Check subscription
        if var_name not in self.subscriptions:
            global_trace.add_log(
                self.agent_id,
                f"Observer: '{var_name}' updated but no subscription. "
                f"(value={new_value!r})"
            )
            return {"message": "No subscription"}

        task_id, priority = self.subscriptions[var_name]   # D3 FIX: unpack tuple

        # 3. Evaluate conditional function
        is_triggered = False
        if self.conditional_function:
            try:
                is_triggered = bool(self.conditional_function(var_name, new_value))
            except Exception as e:
                global_trace.add_log(
                    self.agent_id,
                    f"Observer: conditional_function raised {e} for "
                    f"'{var_name}'. Treating as not triggered."
                )

        if not is_triggered:
            global_trace.add_log(
                self.agent_id,
                f"Observer: '{var_name}' updated but conditional not met. "
                f"No replan."
            )
            return {"message": "Condition not met"}

        # 4. Add trace node
        node_label = (
            f"FAILURE_REPLAN: {var_name}"
            if var_name.endswith("_failed") or var_name.endswith("_error")
            else f"ENV_CHANGE: {var_name}={new_value}"
        )
        node_type     = "REPLAN_TRIGGER" if replan_depth > 0 else "ENVIRONMENT"
        event_node_id = global_trace.add_node(
            label     = node_label,
            agent_id  = self.agent_id,
            node_type = node_type
        )

        # 5. Route based on depth
        if replan_depth == 0:
            # Fresh environmental trigger — RAG selects the task
            context = self._build_context(var_name, new_value)
            global_trace.add_log(
                self.agent_id,
                f"[Observer] ENV signal '{var_name}' — "
                f"routing to evaluate_and_trigger() for RAG task selection"
            )
            await self.triggering_module.evaluate_and_trigger(
                context     = context,
                origin_node = event_node_id
            )

        else:
            # Failure recovery — task_id known from subscription
            depth_tag = f" [replan depth={replan_depth}]"
            global_trace.add_log(
                self.agent_id,
                f"[Observer] Failure signal '{var_name}' → "
                f"recovery task '{task_id}'{depth_tag}"
            )
            await self.triggering_module._activate(
                task_id,
                event_node_id,
                replan_depth=replan_depth
            )

        return {"message": "Success"}


    def _build_context(self, var_name: str, new_value) -> dict:
        try:
            if hasattr(self.lkb, 'state'):
                lkb_snapshot = dict(self.lkb.state)
            elif hasattr(self.lkb, '_params'):
                lkb_snapshot = dict(self.lkb._params)
            elif hasattr(self.lkb, 'get_all'):
                lkb_snapshot = self.lkb.get_all()
            else:
                lkb_snapshot = {}
        except Exception:
            lkb_snapshot = {}

        lkb_snapshot[var_name] = new_value
        return lkb_snapshot

    # ──────────────────────────────────────────────────────────
    # SUBSCRIPTION MANAGEMENT
    # ──────────────────────────────────────────────────────────

    def subscribe(self, var_name: str, task_id: str, priority: int = 10):
       
        self.subscriptions[var_name] = (task_id, priority)   

    def unsubscribe(self, var_name: str):
        self.subscriptions.pop(var_name, None)

    def list_subscriptions(self) -> dict:
        return dict(self.subscriptions)