param([switch]$Lan, [switch]$Demo, [ValidateRange(1,65535)][int]$Port = 8000)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath 'dist/index.html')) {
    npm run build
    if ($LASTEXITCODE -ne 0) { throw '前端构建失败' }
}
Set-Location -LiteralPath (Join-Path $PSScriptRoot 'backend')
$listenAddress = if ($Lan) { '0.0.0.0' } else { '127.0.0.1' }
if ($Demo) {
    $demoRoot = Join-Path $PSScriptRoot 'backend/cache/agent3d-demo'
    $env:QJQN_DB_PATH = Join-Path $demoRoot 'demo.sqlite3'
    if (-not (Test-Path -LiteralPath $env:QJQN_DB_PATH)) { throw '演示缓存尚未准备好' }
    $env:QJQN_OUTPUT_DIR = Join-Path $demoRoot 'models'
    $env:QJQN_PRELOAD_MODELS = 'false'
    $env:QJQN_OFFLINE_DEMO = '1'
}
function Test-BackendRuntime([string]$Runtime, [string[]]$Prefix = @()) {
    & $Runtime @Prefix -c 'import cv2, httpx, onnxruntime, uvicorn; from app.main import app; from app import agent_pipeline' 2>$null
    return $LASTEXITCODE -eq 0
}
$uvicornArgs = @('-m', 'uvicorn', 'app.main:app', '--host', $listenAddress, '--port', "$Port")
$primary = '.venv/Scripts/python.exe'
if ((Test-Path -LiteralPath $primary) -and (Test-BackendRuntime $primary)) {
    & $primary @uvicornArgs
    exit $LASTEXITCODE
}
if (Get-Command conda -ErrorAction SilentlyContinue) {
    $condaArgs = @('run', '--no-capture-output', '-n', 'qjqn-gpu', 'python')
    if (Test-BackendRuntime 'conda' $condaArgs) {
        & conda @condaArgs @uvicornArgs
        exit $LASTEXITCODE
    }
}
$managedRuntime = 'cache/agent3d-default-runtime/Scripts/python.exe'
if ((Test-Path -LiteralPath $managedRuntime) -and (Test-BackendRuntime $managedRuntime)) {
    & $managedRuntime @uvicornArgs
    exit $LASTEXITCODE
}
$cpuRuntime = 'cache/agent3d-runtime/Scripts/python.exe'
if ((Test-Path -LiteralPath $cpuRuntime) -and (Test-BackendRuntime $cpuRuntime)) {
    Write-Host '使用独立的重建服务环境。已配置的云端引擎与 CPU 轮廓可用。'
    & $cpuRuntime @uvicornArgs
    exit $LASTEXITCODE
}
throw '后端环境不可用。可用 Python 安装 backend/requirements-core.txt 到 backend/cache/agent3d-runtime。'
