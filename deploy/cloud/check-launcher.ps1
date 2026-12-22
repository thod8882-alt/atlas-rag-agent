#Requires -Version 7.0
# Exercise only ephemeral databases and a private, short-lived listener.
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
$launcher = Join-Path $root 'start-atlas-cloud.ps1'
$python = Join-Path $root 'output\venvs\cloud\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    $python = Join-Path $root '.venv\Scripts\python.exe'
}
$folder = Join-Path ([IO.Path]::GetTempPath()) ('atlas-launcher-' + [guid]::NewGuid().ToString('N'))
$database = Join-Path $folder 'cloud #1.db'
$missing = Join-Path $folder 'missing.db'
$listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
$listener.Start()
$port = $listener.LocalEndpoint.Port

function Start-AtlasLauncherTest([string] $Path, [string[]] $Options) {
    $info = [Diagnostics.ProcessStartInfo]::new((Join-Path $PSHOME 'pwsh.exe'))
    $info.CreateNoWindow = $true
    $info.UseShellExecute = $false
    $info.WorkingDirectory = $folder
    $info.RedirectStandardInput = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $info.Environment['ATLAS_CLOUD_DB'] = $missing
    foreach ($arg in (@('-NoProfile', '-NonInteractive', '-File', $launcher, '-Database', $Path, '-Port', $port) + $Options)) {
        $info.ArgumentList.Add([string] $arg)
    }
    $process = [Diagnostics.Process]::Start($info)
    $process.StandardInput.Close()
    return $process
}

function Assert-AtlasLauncherExit([string] $Path, [string[]] $Options, [int] $Code, [string] $Message) {
    $child = Start-AtlasLauncherTest $Path $Options
    try {
        if (-not $child.WaitForExit(45000)) { throw 'Launcher check timed out.' }
        $output = $child.StandardOutput.ReadToEnd() + $child.StandardError.ReadToEnd()
        if ($child.ExitCode -ne $Code -or $output -notmatch $Message) { throw "Unexpected launcher result. $output" }
    } finally {
        if (-not $child.HasExited) { $child.Kill($true) }
        $child.Dispose()
    }
}

$seed = @'
from pathlib import Path
import secrets, shutil, sys
sys.path.insert(0, sys.argv[1])
from atlas_cloud import economics, compute
from atlas_cloud.auth import add_user, hash_password
from atlas_cloud.db import Database
target = Path(sys.argv[2])
db = Database(target)
db.migrate(economics.SCHEMA, compute.SCHEMA)
shutil.copyfile(target, target.with_name('empty.db'))
with db() as conn:
    add_user(conn, 'fixture@example.org', hash_password(secrets.token_urlsafe(24)), None, 'owner')
    conn.commit()
    # This second fixture has an owner only in its uncheckpointed WAL.
    shutil.copyfile(target, target.with_name('live.db'))
    shutil.copyfile(str(target) + '-wal', target.with_name('live.db-wal'))
'@

$null = New-Item -Path $folder -ItemType Directory
try {
    Assert-AtlasLauncherExit $missing @('-CheckOnly') 1 '-OwnerEmail'
    Assert-AtlasLauncherExit $missing @('-OwnerEmail', 'owner@example.org') 1 'interactive terminal'
    if (Test-Path -LiteralPath $missing) { throw 'Unexpected database creation.' }
    & $python -I -B -X utf8 -c $seed $root $database
    if ($LASTEXITCODE -ne 0) { throw 'Synthetic database setup failed.' }
    $before = (Get-FileHash -LiteralPath $database).Hash
    Assert-AtlasLauncherExit $database @('-CheckOnly') 1 'port unavailable'
    $listener.Stop()
    Assert-AtlasLauncherExit (Join-Path $folder 'empty.db') @() 1 '-OwnerEmail'
    Assert-AtlasLauncherExit $database @('-OwnerEmail', 'new@example.org') 1 'already exists'
    Assert-AtlasLauncherExit $database @('-CheckOnly') 0 'preflight passed'
    Assert-AtlasLauncherExit (Join-Path $folder 'live.db') @('-CheckOnly') 0 'preflight passed'
    if ($before -ne (Get-FileHash -LiteralPath $database).Hash -or (Test-Path -LiteralPath "$database-wal")) {
        throw 'Read-only preflight changed the closed database or created a journal.'
    }

    $server = Start-AtlasLauncherTest $database @()
    try {
        $deadline = [datetime]::UtcNow.AddSeconds(45)
        do {
            if ($server.HasExited) { throw "Server stopped. $($server.StandardError.ReadToEnd())" }
            Start-Sleep -Milliseconds 400
            try {
                $status = Invoke-RestMethod -Uri "http://127.0.0.1:$port/ready" -NoProxy -TimeoutSec 2 -MaximumRedirection 0
                if ($status.ok -and $status.storage -eq 'sqlite') {
                    Write-Output 'Launcher checks passed, including loopback readiness and the uncheckpointed owner.'
                    return
                }
            } catch [System.Net.Http.HttpRequestException], [System.OperationCanceledException] {
                continue
            }
        } while ([datetime]::UtcNow -lt $deadline)
        throw 'Loopback readiness timed out.'
    } finally {
        if (-not $server.HasExited) { $server.Kill($true) }
        $server.WaitForExit()
        $server.Dispose()
    }
} finally {
    $listener.Stop()
    foreach ($name in @('cloud #1.db', 'live.db', 'empty.db', 'missing.db')) {
        foreach ($suffix in @('', '-wal', '-shm', '-journal')) {
            [IO.File]::Delete((Join-Path $folder ($name + $suffix)))
        }
    }
    [IO.Directory]::Delete($folder, $false)
}
