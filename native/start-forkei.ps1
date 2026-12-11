param(
    [ValidateRange(8, 512)][int]$Envs = 160,
    [ValidateRange(1, 128)][int]$Threads = 8,
    [ValidateRange(1, 1536)][int]$MicroBatch = 192,
    [ValidateRange(100000, 1000000000)][int]$ChunkSteps = 15000000
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$runDir = Join-Path $root 'runs/forkei'
$cuda = Join-Path $root '.deps/cuda'
$fork = Join-Path $root '.deps/forkei/quality-site'
$env:PYTHONPATH = "$cuda;$fork;$(Join-Path $root '.deps/site')"
$python = (Get-Command python).Source
& $python -c "import torch, balatro_env; assert torch.cuda.is_available(); balatro_env.BalatroVecEnv(1, {'reward_win_quality_bonus': 0.06, 'reward_loss_depth_bonus': 0.22}, threads=1); print(torch.cuda.get_device_name())"
if ($LASTEXITCODE) { exit $LASTEXITCODE }

New-Item -ItemType Directory -Force $runDir | Out-Null
$pidFile = Join-Path $runDir 'trainer-pid.txt'
if (Test-Path -LiteralPath $pidFile) {
    $running = Get-Process -Id ([int](Get-Content -LiteralPath $pidFile)) -ErrorAction SilentlyContinue
    if ($running -and $running.ProcessName -eq 'python') {
        throw "The PPO trainer is already running as process $($running.Id)"
    }
}
if (Test-Path -LiteralPath (Join-Path $runDir 'STOP')) {
    throw 'The curriculum is stopped. Remove its STOP file to resume the existing checkpoint.'
}
$started = Get-Date -Format 'yyyyMMdd-HHmmss'
$launch = @{
    FilePath = $python
    ArgumentList = @('-u', 'forkei_curriculum.py', '--envs', "$Envs", '--threads', "$Threads",
        '--rollout', '48', '--batch', '1536', '--micro-batch', "$MicroBatch",
        '--chunk-steps', "$ChunkSteps")
    WorkingDirectory = $root
    WindowStyle = 'Hidden'
    RedirectStandardOutput = Join-Path $runDir "training-$started.log"
    RedirectStandardError = Join-Path $runDir "training-$started.err.log"
    PassThru = $true
}
$process = Start-Process @launch
$process.Id | Set-Content -LiteralPath $pidFile
Write-Output "Training process $($process.Id). Progress log $($launch.RedirectStandardOutput)"
