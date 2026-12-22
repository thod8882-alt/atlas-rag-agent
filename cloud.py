"""Launch the independent Atlas AI Cloud pilot or administer local storage."""

import argparse
import getpass
import logging
import os
import sqlite3
from pathlib import Path

from pydantic import ValidationError

from atlas_cloud import compute, economics
from atlas_cloud.app import create_app, db_path
from atlas_cloud.auth import Credentials, add_user, hash_password
from atlas_cloud.db import Database, audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=db_path())
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="listen on loopback only")
    serve.add_argument("--port", type=int, default=8787)
    sub.add_parser("migrate", help="initialise the schema")
    owner = sub.add_parser("owner", help="create the first owner using a hidden password prompt")
    owner.add_argument("--email", required=True)
    sub.add_parser("backup").add_argument("target", type=Path)
    sub.add_parser("restore").add_argument("source", type=Path)
    args = parser.parse_args(argv)
    if os.name == "posix":
        os.umask(0o077)
    try:
        if args.command == "serve":
            import uvicorn

            logging.basicConfig(level=logging.INFO, format="%(message)s")
            uvicorn.run(
                create_app(args.db), host="127.0.0.1", port=args.port, proxy_headers=False, access_log=False
            )
        elif args.command in ("backup", "restore"):
            from atlas_cloud.backup import backup, restore

            checksum = (
                backup(args.db, args.target) if args.command == "backup" else restore(args.source, args.db)
            )
            print("Verified SQLite snapshot SHA-256", checksum)
        else:
            db = Database(args.db)
            db.migrate(economics.SCHEMA, compute.SCHEMA)
            if args.command == "owner":
                data = Credentials(
                    email=args.email, password=getpass.getpass("Password (12–128 characters): ")
                )
                if data.password != getpass.getpass("Confirm password: "):
                    parser.error("Passwords did not match.")
                encoded = hash_password(data.password)
                with db() as conn:
                    if conn.execute("SELECT 1 FROM users LIMIT 1").fetchone():
                        parser.error("An owner already exists.")
                    add_user(conn, data.email, encoded, None, "owner")
                    audit(conn, None, "owner.bootstrap")
                print("Created the platform owner.")
            else:
                print("Atlas cloud schema ready.")
    except ValidationError:
        parser.error("Use a valid email and a 12–128 character password.")
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
        parser.error(
            f"{args.command} failed ({type(exc).__name__}). Check paths, version, permissions and snapshot."
        )


if __name__ == "__main__":
    main()
