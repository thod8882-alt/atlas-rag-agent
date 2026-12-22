#Requires -Version 7.0
<#
.SYNOPSIS
Start Atlas AI Cloud in this console on 127.0.0.1. Press Ctrl+C to stop.
.EXAMPLE
.\start-atlas-cloud.ps1 -OwnerEmail owner@example.org
.EXAMPLE
.\start-atlas-cloud.ps1 -Database 'output\pilot.db' -Port 8788 -CheckOnly
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateNotNullOrEmpty()] [string] $Database,
    [ValidateRange(1, 65535)] [int] $Port = 8787,
    [switch] $CheckOnly,
    [ValidatePattern('^[^\s@]+@[^\s@]+\.[^\s@]+$')] [string] $OwnerEmail
)
$ErrorActionPreference = 'Stop'
if ($CheckOnly -and $OwnerEmail) { throw 'Run -CheckOnly separately from -OwnerEmail.' }
$python = Join-Path $PSScriptRoot 'output\venvs\cloud\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw 'Prepare the cloud environment using docs/HANDOVER.md first.'
    }
    Write-Warning 'Using the shared .venv. Prefer the isolated cloud environment in docs/HANDOVER.md.'
}
if (-not $Database) { $Database = $env:ATLAS_CLOUD_DB ?? 'output\cloud\cloud.db' }
if ([string]::IsNullOrWhiteSpace($Database)) { throw 'Choose a local database file.' }
$Database = [IO.Path]::GetFullPath($Database, $PSScriptRoot)
if ($Database.StartsWith('\\') -or [IO.DriveInfo]::new($Database).DriveType -eq 'Network') {
    throw 'Use a local disk for the cloud database.'
}

# Isolated Python imports only the selected environment and this checkout.
# Pass arguments separately so paths and email addresses never become code.
$launch = @'
import os, socket, sqlite3, sys
from contextlib import closing
from pathlib import Path

root, filename, port, action, *email = sys.argv[1:]
os.chdir(root)
sys.path.insert(0, root)
from atlas_cloud import backup

try:
    path = backup._path(Path(filename))
    journals = any(backup._adjacent(path, suffix).exists() for suffix in backup._JOURNALS)
    if backup._adjacent(path, '.sha256').exists():
        sys.exit('Restore this snapshot to a new path before launching. See docs/RECOVERY.md.')
    owner = False
    if path.exists():
        backup._input(path, online=True)
        # SQLite needs the live WAL when present. Avoid creating sidecars on a closed file.
        with closing(backup._read_only(path, immutable=not journals)) as db:
            db.execute('BEGIN')
            backup._identity(db)
            owner = bool(db.execute('SELECT 1 FROM users WHERE role=? AND org_id IS NULL', ('owner',)).fetchone())
            if not owner and db.execute('SELECT 1 FROM users LIMIT 1').fetchone():
                sys.exit('Accounts exist without a platform owner. Review docs/RECOVERY.md.')
    elif journals:
        sys.exit('Database missing with journals present. Review docs/RECOVERY.md.')
except (OSError, sqlite3.Error, ValueError):
    sys.exit('Cannot verify this Atlas Cloud database. Check its path, permissions and docs/RECOVERY.md.')

if owner and email:
    sys.exit('An owner already exists. Omit -OwnerEmail to start.')
if not owner and not email:
    sys.exit(r'No cloud owner found. Check the path or run .\start-atlas-cloud.ps1 -OwnerEmail owner@example.org with your email and the same database.')
if email and not (sys.stdin.isatty() and sys.stderr.isatty()):
    sys.exit('Owner setup requires an interactive terminal with hidden password input.')
try:
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', int(port)))
except OSError:
    sys.exit('Loopback port unavailable. Choose another -Port or stop the previous server.')
try:
    import uvicorn
    import cloud
except ImportError:
    sys.exit('Cloud dependencies are incomplete. See docs/HANDOVER.md.')
if action == 'check':
    sys.exit(0)

args = ['--db', str(path)]
if email:
    cloud.main([*args, 'owner', '--email', email[0]])
print(f'Starting Atlas AI Cloud at http://127.0.0.1:{port}/  Press Ctrl+C to stop.', flush=True)
cloud.main([*args, 'serve', '--port', port])
'@
$mode = if ($CheckOnly) { 'check' } else { 'serve' }
$arguments = @($PSScriptRoot, $Database, $Port, $mode)
if ($OwnerEmail) { $arguments += $OwnerEmail }
& $python -I -B -X utf8 -c $launch @arguments
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($CheckOnly) { Write-Output "Atlas Cloud preflight passed for http://127.0.0.1:$Port/. No server started." }
