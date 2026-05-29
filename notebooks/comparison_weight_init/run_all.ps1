# run_all.ps1
# Educational Commenting (for beginner programmers):
# This PowerShell script automates the execution of KAN-CPN benchmark workflows:
# 1. It locates all YAML configuration files in the same directory as this script.
# 2. It changes the directory to the project root (where go.mod and main.go live).
# 3. It runs the Go engine with "go run . --config <path_to_yaml>" for each configuration.
# 4. It locates all Jupyter Notebook files (.ipynb) in this directory.
# 5. It executes each notebook on the command line using "python -m nbconvert", saving results/graphs inplace.

# Force PowerShell to continue running the next commands if an individual run encounters an error.
$ErrorActionPreference = "Continue"

# Resolve the directory of this script (using the automatic variable $PSScriptRoot)
$NotebookDir = $PSScriptRoot
# The project root is two levels up from this folder (notebooks/comparison_weight_init/)
$ProjectRoot = Resolve-Path (Join-Path $NotebookDir "..\..")

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host " KAN-CPN End-to-End Execution & Visualizer Rebuild Tool (PowerShell)" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "Notebook Directory: $NotebookDir"
Write-Host "Project Root:      $ProjectRoot`n"

# 1. Discover YAML blueprints
# Get-ChildItem is PowerShell's command to list files, filtering for '.yaml' extensions.
$YamlFiles = Get-ChildItem -Path $NotebookDir -Filter *.yaml | Sort-Object Name

if ($YamlFiles.Count -eq 0) {
    Write-Error "No YAML blueprint configuration files found in $NotebookDir"
    exit 1
}

Write-Host "[+] Found $($YamlFiles.Count) YAML blueprint(s) to execute:" -ForegroundColor Green
foreach ($file in $YamlFiles) {
    Write-Host "  - $($file.Name)" -ForegroundColor DarkGreen
}
Write-Host "----------------------------------------------------------------------"

# 2. Execute Go CPN Engine for each blueprint
# Push-Location behaves like 'pushd', saving our current directory and switching to the project root.
Push-Location $ProjectRoot

$YamlCount = 0
foreach ($yamlFile in $YamlFiles) {
    $YamlCount++
    # Construct relative config path from project root (e.g. notebooks/comparison_weight_init/file.yaml)
    $RelativeConfig = Join-Path "notebooks" "comparison_weight_init" $yamlFile.Name
    
    Write-Host "`n[$YamlCount/$($YamlFiles.Count)] Running blueprint: $($yamlFile.Name)..." -ForegroundColor Yellow
    $StartTime = [DateTime]::Now
    
    # Run the Go command line tool
    go run . --config $RelativeConfig
    
    $ElapsedTime = ([DateTime]::Now - $StartTime).TotalSeconds
    
    # $LASTEXITCODE holds the return code of the last external executable that ran (0 = success).
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  [-] [ERROR] Failed running $($yamlFile.Name) (elapsed: $($ElapsedTime.ToString('F2'))s)" -ForegroundColor Red
    } else {
        Write-Host "  [+] [SUCCESS] Completed $($yamlFile.Name) in $($ElapsedTime.ToString('F2'))s" -ForegroundColor Green
    }
}

# Pop-Location acts like 'popd', returning us to our original directory ($NotebookDir)
Pop-Location

# 3. Discover and execute Jupyter notebooks
Write-Host "`n======================================================================" -ForegroundColor Cyan
Write-Host " Running Visualizer Jupyter Notebooks" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

# Find all Jupyter notebooks (.ipynb) in the current directory
$NotebookFiles = Get-ChildItem -Path $NotebookDir -Filter *.ipynb | Sort-Object Name

if ($NotebookFiles.Count -eq 0) {
    Write-Host "[-] No Jupyter Notebooks (.ipynb) found to run." -ForegroundColor Yellow
    exit 0
}

Write-Host "[+] Found $($NotebookFiles.Count) Jupyter Notebook(s) to execute/rebuild:" -ForegroundColor Green
foreach ($nb in $NotebookFiles) {
    Write-Host "  - $($nb.Name)" -ForegroundColor DarkGreen
}
Write-Host "----------------------------------------------------------------------"

$NbCount = 0
foreach ($notebook in $NotebookFiles) {
    $NbCount++
    Write-Host "`n[$NbCount/$($NotebookFiles.Count)] Executing notebook: $($notebook.Name)..." -ForegroundColor Yellow
    $StartTime = [DateTime]::Now
    
    # Execute the notebook inplace using nbconvert.
    # This runs all cells and saves the updated notebook (with computed output cells/charts) directly in the file.
    python -m nbconvert --to notebook --execute --inplace $notebook.FullName
    
    $ElapsedTime = ([DateTime]::Now - $StartTime).TotalSeconds
    
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  [-] [ERROR] Failed to execute $($notebook.Name) (elapsed: $($ElapsedTime.ToString('F2'))s)" -ForegroundColor Red
    } else {
        Write-Host "  [+] [SUCCESS] Executed and saved $($notebook.Name) in $($ElapsedTime.ToString('F2'))s" -ForegroundColor Green
    }
}

Write-Host "`n======================================================================" -ForegroundColor Cyan
Write-Host " All tasks processed. End-to-end execution completed!" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan
