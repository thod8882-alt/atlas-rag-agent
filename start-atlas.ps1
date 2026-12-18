# Start the local server without taking over a terminal. Never stop an existing process.
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$folder = Join-Path $PSScriptRoot 'output'
$health = 'http://127.0.0.1:8765/health'

if (-not (Test-Path -LiteralPath $python)) {
    throw 'Set up the project environment first. See README.md.'
}
if (Get-NetTCPConnection -State Listen -LocalPort 8765 -ErrorAction SilentlyContinue) {
    & $python -B -X utf8 (Join-Path $PSScriptRoot 'serve.py') --status
    if ($LASTEXITCODE -ne 0) { throw 'Port 8765 is unavailable. No process was changed.' }
    return
}
[void][System.IO.Directory]::CreateDirectory($folder)
$log = Join-Path $folder 'atlas-server.log'
$server = Start-Process -FilePath $python -WorkingDirectory $PSScriptRoot -ArgumentList @('-B', '-X', 'utf8', 'serve.py') -PassThru -WindowStyle Hidden -RedirectStandardError $log
for ($attempt = 0; $attempt -lt 30; $attempt++) {
    Start-Sleep -Milliseconds 500
    if ($server.HasExited) { throw "Server exited. Check $log" }
    try {
        $status = Invoke-RestMethod -Uri $health -TimeoutSec 2 -NoProxy
    } catch {
        continue
    }
    if ($status.ok) {
        $listener = Get-NetTCPConnection -LocalAddress 127.0.0.1 -State Listen -LocalPort 8765
        Write-Output "Atlas is ready at http://127.0.0.1:8765/ (PID $($listener.OwningProcess))"
        return
    }
}
throw "Atlas did not respond in time. Check $log"
