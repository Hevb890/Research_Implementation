class WorldModel:
    def __init__(self, initial_params):
        self.params = {k: {"value": v, "subscribers": []} for k, v in initial_params.items()}
        

    def update_parameters(self, var_name, new_value):
        if var_name in self.params and self.params[var_name]["value"] != new_value:
            self.params[var_name]["value"] = new_value
            for callback in self.params[var_name]["subscribers"]:
                callback(var_name, new_value)

    def subscribe(self, var_name, callback):
        if var_name in self.params:
            self.params[var_name]["subscribers"].append(callback)