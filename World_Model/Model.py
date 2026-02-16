class WorldModel:
    def __init__(self, initial_params):
        """Global Parameters of the World Model
        initial_params = {
            param_name : {value: x, subscribers: [List of agents IDs]}
        }
        """
        self.initial_params = initial_params

    def update_parameters(self, var_name, new_value):
        if var_name not in self.initial_params:
            self.initial_params[var_name] = {"value": new_value, "subscribers":[]}
            return
        param_entry = self.initial_params[var_name]
        if param_entry["value"] != new_value:
            param_entry["value"] = new_value
            
            # Notifying the subscribers
            for callback in param_entry["subscribers"]:
                callback(var_name, new_value)

    def subscribe(self, var_name, callback):
        if var_name not in self.initial_params:
            self.initial_params[var_name] = {"value": None, "subscribers":[]}
        self.initial_params[var_name]["subscribers"].append(callback)

    def get_parameter(self, var_name):
        return self.initial_params.get(var_name, {}).get("value", None)