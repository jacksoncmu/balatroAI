$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$tools = Join-Path $root '.deps/native'
$env:RUSTUP_HOME = Join-Path $tools 'rustup'
$env:CARGO_HOME = Join-Path $tools 'cargo'
$env:PYO3_PYTHON = (Get-Command python).Source
$env:CARGO_TARGET_DIR = Join-Path $tools 'target'
$checkout = Join-Path $tools 'jackdaw'

python (Join-Path $PSScriptRoot 'install_search.py') $checkout
if ($LASTEXITCODE) { exit $LASTEXITCODE }

$manifest = Join-Path $checkout 'Cargo.toml'
& (Join-Path $env:CARGO_HOME 'bin/cargo.exe') +stable build --offline --locked --release --manifest-path $manifest -p jackdaw-py --no-default-features
if ($LASTEXITCODE) { exit $LASTEXITCODE }

$site = Join-Path $tools 'site'
New-Item -ItemType Directory -Force $site | Out-Null
Copy-Item -LiteralPath (Join-Path $checkout 'jackdaw') -Destination $site -Recurse -Force
Copy-Item -LiteralPath (Join-Path $env:CARGO_TARGET_DIR 'release/_core.dll') -Destination (Join-Path $site 'jackdaw/_core.pyd') -Force
$env:PYTHONPATH = "$site;$(Join-Path $root '.deps/site')"
python -c "from jackdaw import _core; assert hasattr(_core.Game,'policy_play_options'); print(_core.__file__)"
exit $LASTEXITCODE
