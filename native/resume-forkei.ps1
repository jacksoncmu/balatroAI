$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$runDir = Join-Path $root 'runs/forkei'
$status = Get-Content -LiteralPath (Join-Path $runDir 'status.json') -Raw | ConvertFrom-Json
$stage = Join-Path $runDir "stake-$($status.stake)"
$config = Get-Content -LiteralPath (Join-Path $stage 'config.json') -Raw | ConvertFrom-Json
$stopFile = Join-Path $runDir 'STOP'
if (Test-Path -LiteralPath $stopFile) {
    Remove-Item -LiteralPath $stopFile
}
& (Join-Path $PSScriptRoot 'start-forkei.ps1') -Envs $config.n_envs -Threads $config.threads -MicroBatch $config.micro_batch
