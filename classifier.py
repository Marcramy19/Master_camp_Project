def classify_image(features_dict, rules):
    """
    features_dict: A dictionary of the image's extracted features.
    rules: A list of ClassificationRule objects from the database.
    """
    if not rules:
        return "Unknown" # No rules configured yet
        
    # We evaluate rules in order. The first rule that matches wins.
    for rule in rules:
        param_value = features_dict.get(rule.parameter)
        
        # Skip if the feature doesn't exist
        if param_value is None:
            continue
            
        # Evaluate the mathematical condition
        condition_met = False
        if rule.operator == '<' and param_value < rule.value:
            condition_met = True
        elif rule.operator == '>' and param_value > rule.value:
            condition_met = True
        elif rule.operator == '<=' and param_value <= rule.value:
            condition_met = True
        elif rule.operator == '>=' and param_value >= rule.value:
            condition_met = True
        elif rule.operator == '==' and param_value == rule.value:
            condition_met = True
            
        # If the condition is true, we assign the target label and stop checking
        if condition_met:
            return rule.target_label
            
    return "Unknown" # If no rules matched