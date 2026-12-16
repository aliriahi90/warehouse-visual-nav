param(
    [string]$Checkpoint = "runs/dino_flow_h10.pt",
    [string]$Calibration = "runs/flow_uncertainty_calibration.json",
    [int]$Samples = 6,
    [int]$FlowSteps = 8,
    [int]$Episodes = 5,
    [int]$Seed = 20000,
    [string]$Tag = "unc_pilot",
    [string[]]$Conditions = @("clean")
)
$ErrorActionPreference = "Stop"
if ($Episodes -lt 1 -or $Samples -lt 2 -or $FlowSteps -lt 1 -or $Tag -notmatch '^[a-zA-Z0-9_-]+$') { throw "Invalid settings" }
if (!(Test-Path $Checkpoint) -or !(Test-Path $Calibration)) { throw "Missing checkpoint or calibration" }
$Dir = "runs/$Tag"
if (Test-Path $Dir) { throw "Output already exists: $Dir. Use a new tag." }
$AllConditions = @("clean","unmapped","dim","dropout")
foreach ($Condition in $Conditions) { if ($Condition -notin $AllConditions) { throw "Unknown condition: $Condition" } }
if (($Conditions | Select-Object -Unique).Count -ne $Conditions.Count) { throw "Duplicate condition" }
New-Item -ItemType Directory -Path $Dir | Out-Null
$Manifest = [ordered]@{}
function Invoke-Python([string[]]$Arguments) {
    Write-Host "python $($Arguments -join ' ')"
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python returned $LASTEXITCODE" }
}
foreach ($Condition in $Conditions) {
    $Scene = @()
    $Sensor = @()
    switch ($Condition) {
        unmapped { $Scene = @("--layout","offset","--clutter","unmapped","--clutter-pattern","b","--challenge-only") }
        dim { $Scene = @("--lighting","dim") }
        dropout { $Sensor = @("--sensor-mode","both-missing") }
    }
    $Common = @("--headless","--episodes","$Episodes","--seed","$Seed") + $Scene
    $Reports = [ordered]@{}
    foreach ($Mode in @("raw","uncertainty","shield","hybrid")) {
        $Path = "$Dir/${Condition}_${Mode}.json"
        $Reports[$Mode] = $Path
        Invoke-Python (@("-u","-m","scripts.evaluate_hybrid") + $Common + $Sensor + @("--mode",$Mode,"--checkpoint",$Checkpoint,"--calibration",$Calibration,"--samples","$Samples","--flow-steps","$FlowSteps","--output",$Path))
    }
    $Path = "$Dir/${Condition}_expert.json"
    $Reports["expert_v2"] = $Path
    Invoke-Python (@("-u","-m","scripts.evaluate_diverse") + $Common + @("--policy","expert_v2","--output",$Path))
    $Manifest[$Condition] = $Reports
    $Json = $Manifest | ConvertTo-Json -Depth 8
    # UTF-8 without BOM, including on Windows PowerShell 5.1.
    [IO.File]::WriteAllText((Join-Path (Get-Location).Path "$Dir/manifest.json"), $Json, (New-Object System.Text.UTF8Encoding($false)))
}
Invoke-Python @("-m","scripts.summarize_benchmark","--manifest","$Dir/manifest.json","--output","$Dir/benchmark.json")
