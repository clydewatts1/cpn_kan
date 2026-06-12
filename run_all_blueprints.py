# run_all_blueprints.py
# This script automates the parallel execution of our KAN-CPN benchmark blueprints.

import os
import glob
import subprocess
import time
import sys
import concurrent.futures
import platform
import argparse
import threading
from datetime import datetime

# Thread safety lock for appending to the shared status log file
log_lock = threading.Lock()

def run_blueprint(yaml_file, project_root, binary_path, log_path):
    filename = os.path.basename(yaml_file)
    relative_config = os.path.relpath(yaml_file, project_root)
    
    start_time = time.time()
    # run command so the job can be manually re-run with the same config if needed, and so we can capture stdout/stderr for logging
    print(f"Running blueprint: {filename}...", flush=True)
    print(f"  Command: {binary_path} --config {relative_config}", flush=True)
    
    # Run the compiled binary
    proc = subprocess.run(
        [binary_path, "--config", relative_config],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )
    
    elapsed = time.time() - start_time
    
    # Log status atomically
    status = "SUCCESS" if proc.returncode == 0 else "FAILURE"
    error_msg = proc.stderr if proc.returncode != 0 else ""
    error_clean = error_msg.replace("\n", " ").replace(",", ";").strip() if error_msg else ""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    with log_lock:
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"{timestamp},{filename},{status},{elapsed:.2f},{error_clean}\n")
    
    # Construct output atomically to prevent console interleaving
    output_lines = [f"Running blueprint: {filename}..."]
    if proc.returncode != 0:
        output_lines.append(f"  [ERROR] Failed to run {filename} (elapsed: {elapsed:.2f}s):")
        output_lines.append(proc.stderr)
        success = False
    else:
        output_lines.append(f"  [SUCCESS] Completed {filename} in {elapsed:.2f}s.")
        success = True
        
    print("\n".join(output_lines), flush=True)
    return success, elapsed

def main():
    # Setup argparse for configuration
    parser = argparse.ArgumentParser(description="Run all blueprints in parallel")
    parser.add_argument("-w", "--workers", type=int, default=1, help="Number of parallel workers (default: 1)")
    parser.add_argument("-p", "--pattern", type=str, default="blueprints/**/*.yaml", help="Glob pattern for blueprints (default: blueprints/**/*.yaml)")
    args = parser.parse_args()

    # Resolve the directories
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.exists(os.path.join(script_dir, "go.mod")):
        project_root = script_dir
        blueprint_dir = os.path.join(script_dir, "blueprints")
    elif os.path.exists(os.path.join(script_dir, "..", "go.mod")):
        project_root = os.path.abspath(os.path.join(script_dir, ".."))
        blueprint_dir = script_dir
    else:
        project_root = script_dir
        blueprint_dir = os.path.join(script_dir, "blueprints")
    
    # Ensure results directory exists for status logging
    results_dir = os.path.join(project_root, "results")
    os.makedirs(results_dir, exist_ok=True)
    log_path = os.path.join(results_dir, "run_status.log")
    
    # Initialize log file with header if it does not exist
    if not os.path.exists(log_path):
        with open(log_path, "w", encoding="utf-8") as lf:
            lf.write("timestamp,blueprint,status,elapsed_seconds,error\n")

    print("=" * 70)
    print(" KAN-CPN Parallel Execution")
    print("=" * 70)
    print(f"Script Dir:   {script_dir}")
    print(f"Project Root: {project_root}")
    print(f"Blueprint Dir:{blueprint_dir}")
    print(f"Status Log:   {log_path}\n")

    # Discover blueprint configs using project-root relative patterns by default.
    if os.path.isabs(args.pattern):
        yaml_pattern = args.pattern
    else:
        yaml_pattern = os.path.join(project_root, args.pattern)
    yaml_pattern = os.path.normpath(yaml_pattern)
    yaml_files = [
        f for f in glob.glob(yaml_pattern, recursive=True)
        if os.path.isfile(f)
    ]
    
    if not yaml_files:
        print(f"[-] No YAML blueprints matching pattern '{args.pattern}' found in the blueprints directory.")
        sys.exit(1)
        
    print(f"[+] Found {len(yaml_files)} YAML blueprint(s) to run:")
    for yf in sorted(yaml_files):
        print(f"  - {yf}")
    print(f"[+] Running benchmarks with {args.workers} parallel workers...")
    print("-" * 70)

    # Compile Go program once
    os.chdir(project_root)
    binary_name = "cpn_engine.exe" if platform.system() == "Windows" else "cpn_engine"
    binary_path = os.path.join(project_root, binary_name)
    
    print("[+] Compiling Go engine binary...")
    compile_proc = subprocess.run(["go", "build", "-o", binary_name, "."], capture_output=True, text=True)
    if compile_proc.returncode != 0:
        print("[-] Compilation failed:")
        print(compile_proc.stderr)
        sys.exit(1)
    
    durations = []
    
    try:
        # Run blueprints in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(run_blueprint, yf, project_root, binary_path, log_path): yf 
                for yf in sorted(yaml_files)
            }
            
            for future in concurrent.futures.as_completed(futures):
                success, elapsed = future.result()
                if success:
                    durations.append(elapsed)
    finally:
        # Clean up the compiled binary
        if os.path.exists(binary_path):
            try:
                os.remove(binary_path)
            except Exception:
                pass
            
    print("\n" + "=" * 70)
    print(" All blueprints processed!")
    if durations:
        avg_time = sum(durations) / len(durations)
        print(f" Total successful runs: {len(durations)}")
        print(f" Total time: {sum(durations):.2f}s")
        print(f" Average execution time: {avg_time:.2f}s")
    print("=" * 70)

if __name__ == "__main__":
    main()
