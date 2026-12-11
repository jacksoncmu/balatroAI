$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$fork = Join-Path $root '.deps/forkei'
$toolchain = Join-Path $root '.deps/native'
$env:RUSTUP_HOME = Join-Path $toolchain 'rustup'
$env:CARGO_HOME = Join-Path $toolchain 'cargo'
$env:PYO3_PYTHON = (Get-Command python).Source
$env:CARGO_TARGET_DIR = Join-Path $fork 'target'
$checkout = Join-Path $fork 'source'

python (Join-Path $PSScriptRoot 'install_rewards.py') $checkout
if ($LASTEXITCODE) { exit $LASTEXITCODE }

$manifest = Join-Path $checkout 'engine-py/Cargo.toml'
$ErrorActionPreference = 'Continue'  # cargo writes progress to stderr
& (Join-Path $env:CARGO_HOME 'bin/cargo.exe') +stable build --offline --locked --release --manifest-path $manifest --features extension-module --no-default-features
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$ErrorActionPreference = 'Stop'

$site = Join-Path $fork 'quality-site'
New-Item -ItemType Directory -Force $site | Out-Null
Copy-Item -LiteralPath (Join-Path $env:CARGO_TARGET_DIR 'release/balatro_env.dll') -Destination (Join-Path $site 'balatro_env.pyd') -Force
