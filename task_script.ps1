Write-Output "--- Test 1 ---"
$p1 = Start-Process go -ArgumentList "run . --config missing.yaml" -NoNewWindow -PassThru -RedirectStandardError "err.log" -Wait
$exitCode1 = $p1.ExitCode
$firstError = Get-Content "err.log" -ErrorAction SilentlyContinue | Select-Object -First 1
Write-Output "Exit code: $exitCode1"
Write-Output "First error line: $firstError"

Write-Output ""
Write-Output "--- Test 2 ---"
go run . --config network_config.yaml > run2.log 2>&1
$files2 = @("results/kan_221_compositional_mse_history.csv", "results/kan_221_compositional_final_weights.json", "results/kan_221_compositional_training_config.json")
foreach ($f in $files2) {
    $exists = Test-Path $f
    Write-Output "File $f exists: $exists"
}
$config2 = Get-Content "results/kan_221_compositional_training_config.json" | ConvertFrom-Json
Write-Output "total_cycles: $($config2.total_cycles)"
Write-Output "converged: $($config2.converged)"
Write-Output "learning_rate: $($config2.learning_rate)"

Write-Output ""
Write-Output "--- Test 3 ---"
(Get-Content network_config.yaml) -replace 'prefix: default', 'prefix: none' | Set-Content network_config.none.yaml
go run . --config network_config.none.yaml > run3.log 2>&1
$files3 = @("results/mse_history.csv", "results/final_weights.json", "results/training_config.json")
foreach ($f in $files3) {
    $exists = Test-Path $f
    Write-Output "File $f exists: $exists"
}
Remove-Item network_config.none.yaml

Write-Output ""
Write-Output "--- Test 4 ---"
(Get-Content network_config.yaml) -replace 'learning_rate: 0.0003', 'learning_rate: 0.001' | Set-Content network_config.lr001.yaml
go run . --config network_config.lr001.yaml > run4.log 2>&1
$config4 = Get-Content "results/kan_221_compositional_training_config.json" | ConvertFrom-Json
Write-Output "total_cycles: $($config4.total_cycles)"
Write-Output "converged: $($config4.converged)"
Remove-Item network_config.lr001.yaml

Write-Output ""
Write-Output "--- Test 5 ---"
$modLine = Get-Content go.mod | Select-String "yaml.v3"
$sumCount = (Get-Content go.sum | Select-String "yaml.v3" | Measure-Object).Count
Write-Output "go.mod line: $($modLine.ToString().Trim())"
Write-Output "yaml.v3 count in go.sum: $sumCount"

Write-Output ""
Write-Output "--- Validation Gate: Lint Delta vs main ---"
if (Get-Command python -ErrorAction SilentlyContinue) {
    python .\baseline\check_lint_delta.py --base main
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    py -3 .\baseline\check_lint_delta.py --base main
} else {
    throw "Python interpreter not found (python or py)."
}
if ($LASTEXITCODE -ne 0) {
    throw "Lint delta gate failed."
}
