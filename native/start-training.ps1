param([ValidateRange(1, 128)][int]$Workers = 8)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$runDir = Join-Path $root 'runs/curriculum'
$native = Join-Path $root '.deps/native/site'
$env:PYTHONPATH = "$native;$(Join-Path $root '.deps/site')"
$python = (Get-Command python).Source
& $python -c "from jackdaw import _core; assert hasattr(_core.Game,'policy_shop_outcomes')"
if ($LASTEXITCODE) { exit $LASTEXITCODE }

New-Item -ItemType Directory -Force $runDir | Out-Null
$pidFile = Join-Path $runDir 'trainer-pid.txt'
if (Test-Path -LiteralPath $pidFile) {
    $running = Get-Process -Id ([int](Get-Content -LiteralPath $pidFile)) -ErrorAction SilentlyContinue
    if ($running -and $running.ProcessName -eq 'python') {
        throw "The curriculum trainer is already running as process $($running.Id)"
    }
}
if (Test-Path -LiteralPath (Join-Path $runDir 'STOP')) {
    throw 'The curriculum is stopped. Remove its STOP file to resume the existing checkpoint.'
}
$started = Get-Date -Format 'yyyyMMdd-HHmmss'
$launch = @{
    FilePath = $python
    ArgumentList = @('-u', 'curriculum.py', '--workers', "$Workers")
    WorkingDirectory = $root
    WindowStyle = 'Hidden'
    RedirectStandardOutput = Join-Path $runDir "training-$started.log"
    RedirectStandardError = Join-Path $runDir "training-$started.err.log"
    PassThru = $true
}
$process = Start-Process @launch
$process.Id | Set-Content -LiteralPath $pidFile
Write-Output "Training process $($process.Id). Progress log $($launch.RedirectStandardOutput)"
