# Atlas AI Cloud backup and recovery

The cloud pilot stores its state in one local SQLite database. This procedure covers that file, including customer documents, chats, users, access records, usage, credit grants, subscriptions and compute inventory. It does not include the private chatbot, model files, deployment configuration, environment settings or infrastructure outside the database. Preserve the matching release, migration version and configuration separately.

## Prepare the destination

Use a protected, encrypted local volume with an access-controlled directory owned by the operator. On Windows restrict the directory ACL to the backup service account and designated recovery administrators. On Linux use a private directory with mode 0700 and a restrictive umask. Keep data and snapshots outside the web root, source control, shared folders and build context. Check available space for the database and an additional staged copy.

The CLI does not encrypt snapshots. Use encrypted storage and protect any additional copies in transit and at rest. Keep keys separate from the data. Retain the digest in a trusted inventory outside the snapshot directory. A digest next to its image can detect accidental damage. Anyone able to replace both files could also change the digest.

## Create an online snapshot

The default database is `output/cloud/cloud.db`. Override it using `ATLAS_CLOUD_DB` or the global `--db` option before the command. The examples assume existing directories whose permissions and encryption you have checked. Use a fresh name on every run.

PowerShell 7

```powershell
$python = ".\.venv\Scripts\python.exe"
$stamp = (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
$backup = "D:\AtlasVault\cloud-$stamp.db"
& $python cloud.py --db output/cloud/cloud.db backup $backup
if ($LASTEXITCODE -ne 0) { throw "Backup failed" }
Get-FileHash -LiteralPath $backup -Algorithm SHA256
```

Linux or WSL with a native local filesystem

```bash
umask 077
snapshot="/srv/atlas-vault/cloud-$(date -u +%Y%m%dT%H%M%SZ).db"
.venv/bin/python cloud.py --db /srv/atlas/cloud.db backup "$snapshot" && sha256sum "$snapshot"
```

SQLite copies committed pages using its online backup API, including committed changes in the write-ahead log. Do not copy a running `.db` file on its own. Writes may continue while the backup runs. Large or contested backups time out after about five minutes of retry attempts. Retry during low usage with a new filename.

A successful snapshot consists of the standalone database and an adjacent `.sha256` file. Verify the command exit status and both files. Record the digest, timestamp, release, file size, storage location and operator in the protected inventory. Move the pair to an independent encrypted backup location under your organisation’s access policy. The CLI performs no uploads. An interruption between publishing the digest and the image can leave a digest alone. Treat an incomplete pair as failed.

## Restore to an isolated database

1. Stop writes before any cutover. Record the current database path, release and deployment settings. Preserve the existing database and any adjacent journal files in place. Make a final snapshot if the source remains usable.
2. Choose a trusted snapshot matching the release. Compare its SHA-256 with the protected inventory. Bring both files into a secured local directory. Keep the snapshot closed and unmodified. Do not open it directly as the live database.
3. Choose a fresh target path in an existing secured directory. Keep recovery offline until the checks below are complete. In the following commands `--db` identifies the **new destination** and the argument after `restore` identifies the **snapshot**.

```powershell
$restored = "D:\AtlasRecovery\cloud-$stamp.db"
& $python cloud.py --db $restored restore $backup
if ($LASTEXITCODE -ne 0) { throw "Restore failed" }
Get-FileHash -LiteralPath $restored -Algorithm SHA256
```

```bash
recovered="/srv/atlas-recovery/cloud-$(date -u +%Y%m%dT%H%M%SZ).db"
.venv/bin/python cloud.py --db "$recovered" restore "$snapshot" && sha256sum "$recovered"
```

4. Confirm the restored digest matches the protected record before opening the copy for changes. The verifier checks the digest before reading restored SQLite contents, the Atlas application ID, schema version 1, required tables, SQLite integrity and foreign keys. Existing targets, stale journal companions, links and reparse points are refused. Use ordinary local storage that supports atomic publication. On POSIX, publication uses an exclusive hard link within the destination filesystem. The directory must be protected from concurrent untrusted writers.
5. Reconcile post-snapshot changes before reopening access. Restoring can revive revoked sessions, user accounts, API keys, node credentials and deleted tenant records. Remove expired data, revoke restored credentials as appropriate and arrange fresh sign-in and key issuance. Reconcile manual credits and usage against the external inventory. Drain or reconcile node jobs before admitting work. These actions require operator review and are not performed automatically.
6. In a restricted test environment run `python cloud.py --db <restored-path> serve --port 8788` using the matching environment. Confirm `GET /health` and `GET /ready`. Check expected organisation counts, sample citations, request totals, permissions, and tenant isolation with authorised test accounts. Confirm the recovery process has not re-enabled external network access. Keep all traffic local.
7. Once approved, stop the test server and configure the intended service to use the verified database path. Start a single instance and repeat the checks. Record the newest recovered event, observed data-loss interval, restore duration and sign-off.

## Rollback and drills

Before a release, capture a verified snapshot and preserve the release that produced it. If validation fails, stop the replacement instance and return to the previous matched code and database path. Never point an older binary at a newer schema. If the new version accepted writes, pause traffic and reconcile those changes before rollback. A snapshot alone cannot recover later writes.

No scheduler or off-site replication is installed. Define a backup interval, encrypted retention period, deletion policy, maximum data loss and maximum recovery time with the operator before onboarding customers. Test recovery on an isolated copy after each schema change and regularly thereafter. Check the backup age and last **successful restore** during operational reviews.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests/cloud -p "test_backup.py" -v
```

[Recovery tests](../tests/cloud/test_backup.py) run against disposable databases, including a CLI migration, backup and restore, committed and uncommitted WAL changes, a writable restored database, corrupted images, unsupported schemas, missing tables, invalid foreign keys, existing paths and symbolic-link protection. On Windows accounts unable to create symlinks, the link test supplies simulated reparse metadata. See [the snapshot implementation](../atlas_cloud/backup.py).
