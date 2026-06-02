#---------------------------------------------------------------------------------
# this will generate all blueprints based on test_template.yaml
# place them in the notebooks/comparison_weight_init/blueprints directory
#---------------------------------------------------------------------------------

import os
import yaml

blueprint_dir = "notebooks/comparison_weight_init/blueprints"
os.makedirs(blueprint_dir, exist_ok=True)

test_template_path = "notebooks/comparison_weight_init/test_template.yaml"

with open(test_template_path, "r") as f:
    test_template = yaml.safe_load(f)

init_strategies = ["identity", "zero", "random_uniform", "random_normal", "small_noise", "greville_x2", "greville_sin", "greville_log", "orthogonal"]
# Run multiple tests runs to see the if there is impact multiple runs
test_runs = ['01', '02', '03']
# Resolve data directory (supporting execution from project root or notebooks dir)
data_dir = "data"
if not os.path.exists(data_dir):
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))

# Dynamically discover all dataset tests
data_tests = []
if os.path.exists(data_dir):
    for filename in sorted(os.listdir(data_dir)):
        if filename.startswith("data_") and filename.endswith("_train.csv"):
            full_test_name = filename[len("data_"):-len("_train.csv")]
            # Confirm corresponding test file exists
            if os.path.exists(os.path.join(data_dir, f"data_{full_test_name}_test.csv")):
                data_tests.append(full_test_name)
for test_run in test_runs:
    # Set unique initialization seed for each test run to analyze impact
    test_template["blueprint"]["init_seed"] = 42 + int(test_run)
    
    for full_test_name in data_tests:
        # Strip '_2_1' suffix for clean blueprint naming if present
        if full_test_name.endswith("_2_1"):
            blueprint_name_base = full_test_name[:-4]
        else:
            blueprint_name_base = full_test_name

        # Set data file paths
        test_template["data"]["train"] = f"data/data_{full_test_name}_train.csv"
        test_template["data"]["test"] = f"data/data_{full_test_name}_test.csv"
        
        for init_strategy in init_strategies:
            blueprint_name = f"{blueprint_name_base}_{init_strategy}_{test_run}"
            test_template["blueprint"]["init_strategy"] = init_strategy
            test_template["blueprint"]["name"] = blueprint_name
            test_template["blueprint"]["description"] = f"KAN-CPN benchmark config for {blueprint_name_base} (Run {test_run})"
            
            with open(f"{blueprint_dir}/{blueprint_name}.yaml", "w") as f:
                yaml.dump(test_template, f)




    