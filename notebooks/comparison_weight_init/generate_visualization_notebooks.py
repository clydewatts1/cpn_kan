import os
import glob
import json
import subprocess
import concurrent.futures
from pathlib import Path

# Define the target mathematical functions for each dataset
TARGET_FUNCS = {
    "f1_additive": "def target_func(x0, x1):\n    return x0 + x1",
    "f2_multiply": "def target_func(x0, x1):\n    return x0 * x1",
    "f3_quadratic": "def target_func(x0, x1):\n    return (x0 ** 2) + (x1 ** 2)",
    "f4_trig_add": "def target_func(x0, x1):\n    return np.sin(np.pi * x0) + np.cos(np.pi * x1)",
    "f5_trig_mult": "def target_func(x0, x1):\n    return np.sin(np.pi * x0) * np.cos(np.pi * x1)",
    "f6_rational": "def target_func(x0, x1):\n    return x0 / (x1 + 0.1)",
    "f7_exp_log": "def target_func(x0, x1):\n    return np.exp(x0 * x1) - np.log((x0 ** 2) + (x1 ** 2) + 1)",
    "f8_compositional": "def target_func(x0, x1):\n    return np.exp(np.sin(np.pi * x0) + (x1 ** 2))",
    "f9_high_freq": "def target_func(x0, x1):\n    return np.sin(10 * np.pi * x0) + np.cos(10 * np.pi * x1)",
    "f10_gaussian_ripple": "def target_func(x0, x1):\n    wave = np.sin(4 * np.pi * (x0 * x1))\n    decay = np.exp(-5 * (x0 - 0.5)**2 - 5 * (x1 - 0.5)**2)\n    return wave * decay",
    "f11_mix_complexity": "def target_func(x0, x1):\n    return (x0 ** 2) + (x1)",
    "f12_asym_complexity": "def target_func(x0, x1):\n    return (x0 ** 3) + (x1)",
    "b01_asymmetric": "def target_func(x0, x1):\n    return x0 + 0.01 * x1",
    "b02_step": "def target_func(x0, x1):\n    return np.where(x0 > 0.5, 1.0, 0.0) + 0.1 * x1",
    "b03_saddle": "def target_func(x0, x1):\n    return x0**2 - x1**2",
    "s01_smooth": "def target_func(x0, x1):\n    return np.exp(-(x0**2 + x1**2))",
    "s02_medium": "def target_func(x0, x1):\n    return np.tanh(3 * x0) + np.tanh(3 * x1)",
    "s03_rough": "def target_func(x0, x1):\n    return np.sin(5 * np.pi * x0) * np.sin(5 * np.pi * x1)",
    "d01_linear_reward": "def target_func(x0, x1):\n    return 2*x0 - 1 + 0.5*(2*x1 - 1)",
    "d02_sparse": "def target_func(x0, x1):\n    dist = np.sqrt((x0 - 0.8)**2 + (x1 - 0.8)**2)\n    return np.where(dist < 0.1, 1.0, 0.0)",
    "d03_value": "def target_func(x0, x1):\n    return 1.0 / (1.0 + np.exp(-5*(x0 + x1 - 1)))"
}

def create_notebook_content(blueprint_name, prefix, target_func_code):
    cells = [
        {
            "cell_type": "code",
            "execution_count": None,
            "id": f"{blueprint_name}_cell_1",
            "metadata": {},
            "outputs": [],
            "source": [
                "%load_ext autoreload\n",
                "%autoreload 2\n",
                "import sys\n",
                "import os\n",
                "import kan_utils"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": f"{blueprint_name}_cell_2",
            "metadata": {},
            "outputs": [],
            "source": [
                "import numpy as np\n",
                "from kan_utils import KanVisualizer\n",
                "\n",
                target_func_code + "\n",
                "\n",
                f"vis = KanVisualizer(results_dir='results', prefix='{prefix}', target_func=target_func)"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": f"{blueprint_name}_cell_3",
            "metadata": {},
            "outputs": [],
            "source": [
                "vis.generate_all_plots()"
            ]
        }
    ]
    
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

def execute_notebook(nb_path):
    nb_name = os.path.basename(nb_path)
    print(f"Executing {nb_name}...", flush=True)
    
    # Run nbconvert as a subprocess
    res = subprocess.run([
        "python", "-m", "nbconvert",
        "--to", "notebook",
        "--execute",
        "--inplace",
        nb_path
    ], capture_output=True, text=True)
    
    if res.returncode != 0:
        print(f"  [ERROR] Failed executing {nb_name}:", flush=True)
        print(res.stderr, flush=True)
        return False
    else:
        print(f"  [SUCCESS] Completed {nb_name}.", flush=True)
        return True

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    blueprint_dir = os.path.join(script_dir, "blueprints")
    yaml_files = glob.glob(os.path.join(blueprint_dir, "*_01.yaml"))
    
    strategies = ["identity", "zero", "random_uniform", "random_normal", "small_noise", "greville_x2", "greville_sin", "greville_log", "orthogonal"]
    
    notebook_paths = []
    
    print(f"Found {len(yaml_files)} blueprints matching *_01.yaml.")
    
    for yf in sorted(yaml_files):
        filename = os.path.basename(yf)
        blueprint_name = filename[:-5]  # remove ".yaml"
        
        # Parse dataset name and strategy
        dataset_name = None
        matched_strategy = None
        for strat in strategies:
            suffix = f"_{strat}_01"
            if blueprint_name.endswith(suffix):
                matched_strategy = strat
                dataset_name = blueprint_name[:-len(suffix)]
                break
                
        if not dataset_name or dataset_name not in TARGET_FUNCS:
            print(f"Warning: Could not resolve dataset name or target function for {blueprint_name}")
            continue
            
        target_func_code = TARGET_FUNCS[dataset_name]
        prefix = f"{blueprint_name}_"
        
        nb_json = create_notebook_content(blueprint_name, prefix, target_func_code)
        nb_filename = f"kan_results_visualizer_{blueprint_name}.ipynb"
        nb_path = os.path.join(script_dir, nb_filename)
        
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(nb_json, f, indent=1, ensure_ascii=False)
            f.write("\n")
            
        notebook_paths.append(nb_path)
        
    print(f"Successfully generated {len(notebook_paths)} notebooks.")
    print("Beginning parallel notebook execution...")
    
    # Execute notebooks in parallel using a ProcessPoolExecutor
    # A limit of 4-6 parallel workers is good to avoid overloading CPU/RAM while utilizing multi-core processor
    max_workers = 6
    success_count = 0
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(execute_notebook, path): path for path in notebook_paths}
        for future in concurrent.futures.as_completed(futures):
            path = futures[future]
            try:
                success = future.result()
                if success:
                    success_count += 1
            except Exception as e:
                print(f"Exception executing {os.path.basename(path)}: {e}", flush=True)
                
    print(f"Parallel execution completed: {success_count} / {len(notebook_paths)} successfully executed.")

if __name__ == "__main__":
    main()
