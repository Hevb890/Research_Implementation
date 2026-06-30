from Agent.Core.Trace_Logger import global_trace


class Observer:
    def __init__(self, agent_id, triggering_module, lkb, conditional_function):
        self.agent_id             = agent_id
        self.triggering_module    = triggering_module
        self.lkb                  = lkb
        self.conditional_function = conditional_function
        self.subscriptions        = {}   



    async def on_update_received(self, var_name, new_value, replan_depth: int = 0):
        self.lkb.update_param(var_name, new_value)

        if var_name not in self.subscriptions:
            global_trace.add_log(
                self.agent_id,
                f"Observer: '{var_name}' updated but no subscription. "
                f"(value={new_value!r})"
            )
            return {"message": "No subscription"}

        task_id, priority = self.subscriptions[var_name]   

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

        if replan_depth == 0:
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

    def subscribe(self, var_name: str, task_id: str, priority: int = 10):
       
        self.subscriptions[var_name] = (task_id, priority)   

    def unsubscribe(self, var_name: str):
        self.subscriptions.pop(var_name, None)

    def list_subscriptions(self) -> dict:
        return dict(self.subscriptions)