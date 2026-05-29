# run_and_build_all.py
# Educational Commenting (for beginner Go/Python programmers):
# This script automates the end-to-end execution of our KAN-CPN benchmark workflows:
# 1. It dynamically finds all YAML blueprints using python's `glob` library.
# 2. It runs the Go engine for each blueprint to train the models and export results.
# 3. It dynamically finds all visualizer notebooks (.ipynb) and rebuilds them using `nbconvert`.

import os
import glob
import subprocess
import time
import sys

def main():
    # Resolve the directory where this script is located
    notebook_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Resolve the project root directory (where main.go and go.mod are located, 2 directories up)
    project_root = os.path.abspath(os.path.join(notebook_dir, "..", ".."))
    
    print("=" * 70)
    print(" KAN-CPN Execution & Visualizer Rebuild Tool")
    print("=" * 70)
    print(f"Notebook Dir: {notebook_dir}")
    print(f"Project Root: {project_root}\n")

    # Step 1: Discover and run all Go blueprints (.yaml)
    yaml_pattern = os.path.join(notebook_dir, "*.yaml")
    yaml_files = glob.glob(yaml_pattern)
    
    if not yaml_files:
        print("[-] No YAML blueprints found in the directory.")
        sys.exit(1)
        
    print(f"[+] Found {len(yaml_files)} YAML blueprint(s) to run:")
    for yf in sorted(yaml_files):
        print(f"  - {os.path.basename(yf)}")
    print("-" * 70)

    # We change directory to project root to run "go run ."
    os.chdir(project_root)

    for idx, yaml_file in enumerate(sorted(yaml_files), 1):
        filename = os.path.basename(yaml_file)
        # Construct the config path relative to the project root
        relative_config = os.path.join("notebooks", "comparison_weight_init", filename)
        
        print(f"[{idx}/{len(yaml_files)}] Running blueprint: {filename}...")
        start_time = time.time()
        
        # Execute the Go CPN engine
        proc = subprocess.run(
            ["go", "run", ".", "--config", relative_config],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace"
        )
        
        elapsed = time.time() - start_time
        if proc.returncode != 0:
            print(f"  [ERROR] Failed to run {filename} (elapsed: {elapsed:.2f}s):")
            print(proc.stderr)
        else:
            print(f"  [SUCCESS] Completed in {elapsed:.2f}s.")
            
    print("\n" + "=" * 70)
    
    # Step 2: Discover and rebuild all Jupyter notebooks (.ipynb)
    # We change directory back to the notebook directory for running nbconvert
    os.chdir(notebook_dir)
    
    notebook_pattern = os.path.join(notebook_dir, "*.ipynb")
    notebook_files = glob.glob(notebook_pattern)
    
    if not notebook_files:
        print("[-] No Jupyter Notebooks found to rebuild.")
        sys.exit(0)
        
    print(f"[+] Found {len(notebook_files)} Jupyter Notebook(s) to rebuild:")
    for nf in sorted(notebook_files):
        print(f"  - {os.path.basename(nf)}")
    print("-" * 70)

    for idx, notebook_path in enumerate(sorted(notebook_files), 1):
        notebook_name = os.path.basename(notebook_path)
        print(f"[{idx}/{len(notebook_files)}] Rebuilding notebook: {notebook_name}...")
        start_time = time.time()
        
        # Execute the notebook inplace
        proc = subprocess.run([
            "python", "-m", "nbconvert",
            "--to", "notebook",
            "--execute",
            "--inplace",
            notebook_name
        ], capture_output=True, text=True, encoding="utf-8", errors="replace")
        
        elapsed = time.time() - start_time
        if proc.returncode != 0:
            print(f"  [ERROR] Failed to execute {notebook_name} (elapsed: {elapsed:.2f}s):")
            print(proc.stderr)
        else:
            print(f"  [SUCCESS] Executed and saved in {elapsed:.2f}s.")
            
    print("\n" + "=" * 70)
    print(" All blueprints and notebooks processed successfully!")
    print("=" * 70)

if __name__ == "__main__":
    main()
