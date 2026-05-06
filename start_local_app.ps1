$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonExe = Join-Path $projectRoot ".venv\\Scripts\\python.exe"
$stdoutLog = Join-Path $projectRoot "flask.stdout.log"
$stderrLog = Join-Path $projectRoot "flask.stderr.log"

if (-not (Test-Path $pythonExe)) {
    throw "Virtual environment not found at $pythonExe. Create it first, then install requirements."
}

$existing = Get-NetTCPConnection -LocalPort 5000 -State Listen -ErrorAction SilentlyContinue |
    Select-Object -First 1 -ExpandProperty OwningProcess

if ($existing) {
    Write-Output "App is already running at http://127.0.0.1:5000/ (PID: $existing)"
    exit 0
}

if (Test-Path $stdoutLog) {
    Remove-Item -LiteralPath $stdoutLog -Force
}

if (Test-Path $stderrLog) {
    Remove-Item -LiteralPath $stderrLog -Force
}

$arguments = @(
    "-m", "flask",
    "--app", "app",
    "run",
    "--host", "127.0.0.1",
    "--port", "5000",
    "--no-debugger",
    "--no-reload"
)

$process = Start-Process `
    -FilePath $pythonExe `
    -ArgumentList $arguments `
    -WorkingDirectory $projectRoot `
    -WindowStyle Hidden `
    -RedirectStandardOutput $stdoutLog `
    -RedirectStandardError $stderrLog `
    -PassThru

for ($i = 0; $i -lt 15; $i++) {
    Start-Sleep -Seconds 1
    try {
        $response = Invoke-WebRequest -Uri "http://127.0.0.1:5000/health" -UseBasicParsing -TimeoutSec 3
        if ($response.StatusCode -eq 200) {
            Write-Output "App started at http://127.0.0.1:5000/ (PID: $($process.Id))"
            exit 0
        }
    } catch {
    }
}

Write-Output "The app process started (PID: $($process.Id)), but the health check did not become ready in time."
Write-Output "Check logs:"
Write-Output "  $stdoutLog"
Write-Output "  $stderrLog"
exit 1
