import json
import os
import glob
from pathlib import Path

def generate_notebook(dataset_name, output_path):
    cells = [
        {
            "cell_type": "markdown",
            "id": "title_cell",
            "metadata": {},
            "source": [
                f"# KAN-CPN: Weight Initialization Strategies Comparison for `{dataset_name}`\n",
                f"### Benchmarking Reconstruction Fidelity, Rate of Convergence, and Learning Dynamics on the `{dataset_name}` Dataset\n",
                "\n",
                "Kolmogorov-Arnold Networks (KANs) represent multivariate functions by learning univariate activation functions on the edges of the network. The initialization of these activation functions plays a crucial role in training speed, convergence reliability, and local minima avoidance.\n",
                "\n",
                f"This notebook runs and visualises the training performance of the KAN Colored Petri Net (CPN) engine across **9 different weight initialization strategies** on the `{dataset_name}` dataset.\n",
                "\n",
                "#### The 9 strategies are:\n",
                "1. **`identity`**: Initialises the spline weights to approximate the identity function (default).\n",
                "2. **`zero`**: Initialises all spline weights to zero.\n",
                "3. **`random_uniform`**: Random uniform weights within the weight bounds.\n",
                "4. **`random_normal`**: Random normal weights.\n",
                "5. **`small_noise`**: Identity function with small random perturbations.\n",
                "6. **`greville_x2`**: Initialise spline to approximate the target $x^2$ using Greville abscissae.\n",
                "7. **`greville_sin`**: Initialise spline to approximate the target $\\sin(x)$ using Greville abscissae.\n",
                "8. **`greville_log`**: Initialise spline to approximate the target $\\log(x)$ using Greville abscissae.\n",
                "9. **`orthogonal`**: Initialise spline weights orthogonally."
            ]
        },
        {
            "cell_type": "markdown",
            "id": "setup_md",
            "metadata": {},
            "source": [
                "## 1. Setup and Environment Initialization"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "setup_code",
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import json\n",
                "import glob\n",
                "import subprocess\n",
                "import pandas as pd\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "from pathlib import Path\n",
                "\n",
                "# Configure plotting aesthetics for professional presentation\n",
                "plt.rcParams.update({\n",
                "    'figure.dpi': 150,\n",
                "    'font.size': 10,\n",
                "    'axes.titlesize': 12,\n",
                "    'axes.labelsize': 10,\n",
                "    'legend.fontsize': 9,\n",
                "    'lines.linewidth': 1.5,\n",
                "    'figure.figsize': (10, 5)\n",
                "})"
            ]
        },
        {
            "cell_type": "markdown",
            "id": "runner_md",
            "metadata": {},
            "source": [
                "## 2. Programmatic Execution of CPN Engine\n",
                "\n",
                "We define the strategies and run the Go CPN engine for any configuration that doesn't yet have saved results under `results`."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "runner_code",
            "metadata": {},
            "outputs": [],
            "source": [
                "strategies = [\n",
                "    \"identity\", \"zero\", \"random_uniform\", \"random_normal\", \"small_noise\",\n",
                "    \"greville_x2\", \"greville_sin\", \"greville_log\", \"orthogonal\"\n",
                "]\n",
                "\n",
                "notebook_dir = os.getcwd()\n",
                "project_root = os.path.abspath(os.path.join(notebook_dir, \"..\", \"..\"))\n",
                "results_dir = os.path.join(project_root, \"results\")\n",
                "os.makedirs(results_dir, exist_ok=True)\n",
                f"dataset_name = \"{dataset_name}\"\n",
                "\n",
                "run_runs = False  # Set to True to force-rerun all models\n",
                "for strategy in strategies:\n",
                "    prefix = f\"{dataset_name}_{strategy}_01\"\n",
                "    mse_path = os.path.join(results_dir, f\"{prefix}_mse_history.csv\")\n",
                "    \n",
                "    if run_runs or not os.path.exists(mse_path):\n",
                "        config_file = f\"notebooks/comparison_weight_init/blueprints/{prefix}.yaml\"\n",
                "        print(f\"Running Go CPN engine for strategy: {strategy}...\")\n",
                "        \n",
                "        os.chdir(project_root)\n",
                "        proc = subprocess.run(\n",
                "            [\"go\", \"run\", \".\", \"--config\", config_file],\n",
                "            capture_output=True,\n",
                "            text=True\n",
                "        )\n",
                "        os.chdir(notebook_dir)\n",
                "        \n",
                "        if proc.returncode != 0:\n",
                "            print(f\"  [ERROR] Failed to run {strategy}:\")\n",
                "            print(proc.stderr)\n",
                "        else:\n",
                "            print(f\"  [SUCCESS] Completed {strategy}.\")\n",
                "    else:\n",
                "        print(f\"Results for {strategy} already exist, skipping run.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "id": "load_md",
            "metadata": {},
            "source": [
                "## 3. Load Results Data"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "load_code",
            "metadata": {},
            "outputs": [],
            "source": [
                "results = {}\n",
                "for strategy in strategies:\n",
                "    prefix = f\"{dataset_name}_{strategy}_01\"\n",
                "    mse_file = os.path.join(results_dir, f\"{prefix}_mse_history.csv\")\n",
                "    config_file = os.path.join(results_dir, f\"{prefix}_training_config.json\")\n",
                "    \n",
                "    if os.path.exists(mse_file) and os.path.exists(config_file):\n",
                "        df = pd.read_csv(mse_file)\n",
                "        with open(config_file, \"r\") as f:\n",
                "            cfg = json.load(f)\n",
                "        results[strategy] = {\n",
                "            \"df\": df,\n",
                "            \"config\": cfg\n",
                "        }\n",
                "    else:\n",
                "        print(f\"Warning: Missing results for strategy '{strategy}'\")\n",
                "\n",
                "print(f\"Loaded results for {len(results)} / {len(strategies)} strategies.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "id": "plot_curves_md",
            "metadata": {},
            "source": [
                "## 4. Training and Test MSE Convergence Curves\n",
                "\n",
                "We compare the loss history across all strategies on a log scale. Vertical dashed lines are added at cycles 50, 100, 200, and 300 to show the progression of the learning curves."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "plot_train_code",
            "metadata": {},
            "outputs": [],
            "source": [
                "fig, ax = plt.subplots(figsize=(12, 6))\n",
                "\n",
                "colors = {\n",
                "    \"identity\": \"#1f77b4\",\n",
                "    \"zero\": \"#aec7e8\",\n",
                "    \"random_uniform\": \"#ff7f0e\",\n",
                "    \"random_normal\": \"#ffbb78\",\n",
                "    \"small_noise\": \"#2ca02c\",\n",
                "    \"greville_x2\": \"#98df8a\",\n",
                "    \"greville_sin\": \"#d62728\",\n",
                "    \"greville_log\": \"#ff9896\",\n",
                "    \"orthogonal\": \"#9467bd\"\n",
                "}\n",
                "\n",
                "for strategy, data in results.items():\n",
                "    df = data[\"df\"]\n",
                "    ax.semilogy(df[\"cycle\"], df[\"train_mse\"], label=strategy, color=colors.get(strategy))\n",
                "\n",
                "# Add milestone vertical lines\n",
                "for c in [50, 100, 200, 300]:\n",
                "    ax.axvline(c, color=\"grey\", linestyle=\"--\", alpha=0.5, linewidth=1)\n",
                "    ax.text(c + 1.5, ax.get_ylim()[0] * 2.0, f\"c={c}\", fontsize=8, color=\"grey\")\n",
                "\n",
                "ax.set_xlabel(\"Cycle\")\n",
                "ax.set_ylabel(\"Train MSE (Log Scale)\")\n",
                f"ax.set_title(\"Training MSE Convergence Curves by Weight Initialization ({dataset_name})\")\n",
                "ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')\n",
                "ax.grid(True, which=\"both\", alpha=0.3)\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "plot_test_code",
            "metadata": {},
            "outputs": [],
            "source": [
                "fig, ax = plt.subplots(figsize=(12, 6))\n",
                "\n",
                "for strategy, data in results.items():\n",
                "    df = data[\"df\"]\n",
                "    if \"test_mse\" in df.columns:\n",
                "        ax.semilogy(df[\"cycle\"], df[\"test_mse\"], label=strategy, color=colors.get(strategy))\n",
                "\n",
                "# Add milestone vertical lines\n",
                "for c in [50, 100, 200, 300]:\n",
                "    ax.axvline(c, color=\"grey\", linestyle=\"--\", alpha=0.5, linewidth=1)\n",
                "    ax.text(c + 1.5, ax.get_ylim()[0] * 2.0, f\"c={c}\", fontsize=8, color=\"grey\")\n",
                "\n",
                "ax.set_xlabel(\"Cycle\")\n",
                "ax.set_ylabel(\"Test MSE (Log Scale)\")\n",
                f"ax.set_title(\"Test MSE Convergence Curves by Weight Initialization ({dataset_name})\")\n",
                "ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')\n",
                "ax.grid(True, which=\"both\", alpha=0.3)\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "id": "milestones_md",
            "metadata": {},
            "source": [
                "## 5. Milestone MSE Diagnostics (Cycles 50, 100, 200, 300)\n",
                "\n",
                "To understand the exact rate and quality of convergence across different phases of learning, we extract the Train and Test MSE values at exactly cycles 50, 100, 200, and 300."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "milestones_code",
            "metadata": {},
            "outputs": [],
            "source": [
                "milestones = [50, 100, 200, 300]\n",
                "milestone_rows = []\n",
                "\n",
                "for strategy, data in results.items():\n",
                "    df = data[\"df\"]\n",
                "    row = {\"Strategy\": strategy}\n",
                "    \n",
                "    for c in milestones:\n",
                "        # Find the last cycle entry <= milestone cycle c\n",
                "        sub = df[df[\"cycle\"] <= c]\n",
                "        if len(sub) > 0:\n",
                "            row[f\"Train MSE @{c}\"] = sub[\"train_mse\"].iloc[-1]\n",
                "            row[f\"Test MSE @{c}\"] = sub[\"test_mse\"].iloc[-1] if \"test_mse\" in df.columns else np.nan\n",
                "        else:\n",
                "            row[f\"Train MSE @{c}\"] = np.nan\n",
                "            row[f\"Test MSE @{c}\"] = np.nan\n",
                "            \n",
                "    row[\"Final Test MSE\"] = df[\"test_mse\"].iloc[-1] if \"test_mse\" in df.columns else np.nan\n",
                "    row[\"Total Cycles\"] = len(df)\n",
                "    milestone_rows.append(row)\n",
                "\n",
                "milestone_df = pd.DataFrame(milestone_rows)\n",
                "milestone_df = milestone_df.sort_values(by=\"Final Test MSE\")\n",
                "print(\"=== MSE Milestones (Cycles 50, 100, 200, 300) ===\")\n",
                "milestone_df"
            ]
        },
        {
            "cell_type": "markdown",
            "id": "summary_md",
            "metadata": {},
            "source": [
                "## 6. Performance Summary Comparison Table\n",
                "\n",
                "We compile key metrics such as initial/final Train MSE, final Test MSE, total training cycles, and whether the training converged according to convergence criteria."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "summary_code",
            "metadata": {},
            "outputs": [],
            "source": [
                "summary_data = []\n",
                "\n",
                "for strategy, data in results.items():\n",
                "    df = data[\"df\"]\n",
                "    cfg = data[\"config\"]\n",
                "    \n",
                "    initial_train_mse = df[\"train_mse\"].iloc[0]\n",
                "    final_train_mse = df[\"train_mse\"].iloc[-1]\n",
                "    final_test_mse = df[\"test_mse\"].iloc[-1] if \"test_mse\" in df.columns else np.nan\n",
                "    \n",
                "    total_cycles = len(df)\n",
                "    converged = cfg.get(\"converged\", False)\n",
                "    \n",
                "    summary_data.append({\n",
                "        \"Strategy\": strategy,\n",
                "        \"Initial Train MSE\": initial_train_mse,\n",
                "        \"Final Train MSE\": final_train_mse,\n",
                "        \"Final Test MSE\": final_test_mse,\n",
                "        \"Cycles\": total_cycles,\n",
                "        \"Converged\": converged\n",
                "    })\n",
                "\n",
                "summary_df = pd.DataFrame(summary_data)\n",
                "summary_df = summary_df.sort_values(by=\"Final Test MSE\")\n",
                "summary_df"
            ]
        },
        {
            "cell_type": "markdown",
            "id": "charts_md",
            "metadata": {},
            "source": [
                "## 7. Visualization of Convergence Performance\n",
                "\n",
                "We plot the Final Test MSE and the number of cycles to converge across all weight initialization strategies."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "charts_code",
            "metadata": {},
            "outputs": [],
            "source": [
                "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))\n",
                "\n",
                "summary_df_sorted_mse = summary_df.sort_values(by=\"Final Test MSE\")\n",
                "summary_df_sorted_cycles = summary_df.sort_values(by=\"Cycles\")\n",
                "\n",
                "# Final Test MSE Chart\n",
                "ax1.bar(\n",
                "    summary_df_sorted_mse[\"Strategy\"], \n",
                "    summary_df_sorted_mse[\"Final Test MSE\"], \n",
                "    color=[colors.get(s, \"#7f7f7f\") for s in summary_df_sorted_mse[\"Strategy\"]],\n",
                "    edgecolor='black', alpha=0.85\n",
                ")\n",
                "ax1.set_yscale(\"log\")\n",
                "ax1.set_ylabel(\"Final Test MSE (Log Scale)\")\n",
                "ax1.set_title(\"Final Test MSE by Strategy (Lower is Better)\")\n",
                "ax1.set_xticklabels(summary_df_sorted_mse[\"Strategy\"], rotation=45, ha=\"right\")\n",
                "ax1.grid(True, which=\"both\", alpha=0.3)\n",
                "\n",
                "# Cycles to Converge Chart\n",
                "ax2.bar(\n",
                "    summary_df_sorted_cycles[\"Strategy\"], \n",
                "    summary_df_sorted_cycles[\"Cycles\"], \n",
                "    color=[colors.get(s, \"#7f7f7f\") for s in summary_df_sorted_cycles[\"Strategy\"]],\n",
                "    edgecolor='black', alpha=0.85\n",
                ")\n",
                "ax2.set_ylabel(\"Cycles to Converge\")\n",
                "ax2.set_title(\"Training Cycles by Strategy (Lower is Better)\")\n",
                "ax2.set_xticklabels(summary_df_sorted_cycles[\"Strategy\"], rotation=45, ha=\"right\")\n",
                "ax2.grid(True, which=\"both\", alpha=0.3)\n",
                "\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "id": "analysis_md",
            "metadata": {},
            "source": [
                "## 8. Analysis & Key Takeaways\n",
                "\n",
                "1. **Rate of Convergence**:\n",
                "   - Look at the strategies with the fewest cycles. Strategies like `identity`, `small_noise`, or `orthogonal` tend to converge fast because they start in a region with clear gradient directions.\n",
                "   \n",
                "2. **Overcoming Bad Prior Knowledge (The Greville Abscissae Targets)**:\n",
                "   - The `greville_x2`, `greville_sin`, and `greville_log` models were purposefully initialized to approximate functions *other* than the true target.\n",
                "   - Observing if and how quickly these models escape their initialization targets and find the true relationship is a strong indicator of the optimization robustness in the CPN architecture.\n",
                "   \n",
                "3. **Zero Initialization Stability**:\n",
                "   - Standard networks initialized to all-zeros suffer from symmetry issues. In the CPN network, check if the `zero` strategy manages to converge or gets trapped in a high-MSE state."
            ]
        }
    ]
    
    notebook_json = {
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
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(notebook_json, f, indent=1)
    print(f"Generated comparison notebook at {output_path}")


def main():
    notebooks_dir = Path(r"c:\KANCPN\cpn_kan\notebooks\comparison_weight_init")
    # Looking for files like kan_results_visualizer_f1_additive_identity_01.ipynb
    ipynb_files = list(notebooks_dir.glob("kan_results_visualizer_*_identity_01.ipynb"))
    
    if not ipynb_files:
        print("No ipynb files found to extract datasets from!")
        return

    datasets = []
    for f in ipynb_files:
        # kan_results_visualizer_f1_additive_identity_01.ipynb -> f1_additive
        ds_name = f.name.replace("kan_results_visualizer_", "").replace("_identity_01.ipynb", "")
        datasets.append(ds_name)
        
    print(f"Found {len(datasets)} datasets. Generating comparison notebooks...")
    
    for ds in datasets:
        out_path = notebooks_dir / f"kan_results_comparison_{ds}.ipynb"
        generate_notebook(ds, out_path)

if __name__ == "__main__":
    main()
