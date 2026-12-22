"""Start or check a Gemini supervised-tuning job on Vertex AI. This uploads nothing itself,
but the job reads your training files from Cloud Storage and Google trains on them.

    .venv\\Scripts\\python.exe tune_gemini.py --project my-project --train-uri gs://bucket/train.jsonl \\
        --validation-uri gs://bucket/validation.jsonl --i-understand-data-is-uploaded
    .venv\\Scripts\\python.exe tune_gemini.py --project my-project --status projects/.../tuningJobs/123

Set up Application Default Credentials and check Google's list of tunable models and regions.
https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-supervised-tuning
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from typing import Any

ADAPTERS = {"1": "ADAPTER_SIZE_ONE", "2": "ADAPTER_SIZE_TWO", "4": "ADAPTER_SIZE_FOUR",
            "8": "ADAPTER_SIZE_EIGHT", "16": "ADAPTER_SIZE_SIXTEEN"}


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", required=True, help="Google Cloud project ID")
    parser.add_argument("--location", default="us-central1",
                        help="tuning region; check Google's list for your base model (default us-central1)")
    parser.add_argument("--status", metavar="JOB", help="show a tuning job's state and tuned endpoint")
    parser.add_argument("--base-model", default="gemini-3.5-flash",
                        help="a tunable Gemini model; gemini-3.5-flash-lite may not be tunable")
    parser.add_argument("--train-uri", help="gs:// URI of train.jsonl")
    parser.add_argument("--validation-uri", help="gs:// URI of validation.jsonl")
    parser.add_argument("--display-name", default="atlas-quote-selector")
    parser.add_argument("--epochs", type=int, default=None, help="leave unset to use Google's default")
    parser.add_argument("--adapter-size", choices=sorted(ADAPTERS, key=int), default=None)
    parser.add_argument("--learning-rate-multiplier", type=float, default=None)
    parser.add_argument("--i-understand-data-is-uploaded", action="store_true",
                        help="confirm that Google will train on the questions and library passages in the files")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z][a-z0-9-]{4,29}", args.project):
        parser.error("Use a valid Google Cloud project ID.")
    if not args.status:
        for name in ("train_uri", "validation_uri"):
            value = getattr(args, name)
            if not value or not re.fullmatch(r"gs://[a-z0-9][a-z0-9._-]{1,220}/\S+\.jsonl", value):
                parser.error(f"--{name.replace('_', '-')} must be a gs:// URI of a .jsonl file.")
        if args.epochs is not None and not 1 <= args.epochs <= 100:
            parser.error("Use between 1 and 100 epochs.")
        if args.learning_rate_multiplier is not None and not 0 < args.learning_rate_multiplier < math.inf:
            parser.error("Choose a finite positive learning rate multiplier.")
    return args


def describe_upload(args: argparse.Namespace) -> str:
    """Show actual destinations. Local statistics may belong to a different dataset."""
    return "\n".join([
        f"Vertex AI tuning of {args.base_model} in {args.project} ({args.location}) is billable.",
        f"Training file    {args.train_uri}",
        f"Validation file  {args.validation_uri}",
        "Confirm that Google may process both files, including the questions, passages and target quotes.",
    ])


def client(args: argparse.Namespace) -> Any:
    from google import genai
    return genai.Client(vertexai=True, project=args.project, location=args.location)


def show(job: Any, project: str) -> None:
    state = getattr(job.state, "value", job.state)
    print(f"Job: {job.name}\nState: {state}")
    endpoint = getattr(getattr(job, "tuned_model", None), "endpoint", None)
    if endpoint:
        location = endpoint.split("/locations/", 1)[1].split("/", 1)[0] if "/locations/" in endpoint else ""
        # Resource names may embed a numeric project number. The SDK setup uses the caller's project ID.
        print("Tuned endpoint:", endpoint)
        print("Add to .env and restart Atlas:")
        print(f"  GEMINI_VERTEX_PROJECT={project}\n  GEMINI_VERTEX_LOCATION={location}\n"
              f"  GEMINI_VERTEX_ENDPOINT={endpoint}")
    if getattr(job, "error", None):
        print("Error:", job.error)


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    if args.status:
        show(client(args).tunings.get(name=args.status), args.project)
        return 0
    print(describe_upload(args))
    if not args.i_understand_data_is_uploaded:
        print("\nNot started. Re-run with --i-understand-data-is-uploaded to start the tuning job.", file=sys.stderr)
        return 2
    from google.genai import types
    config = types.CreateTuningJobConfig(
        tuned_model_display_name=args.display_name,
        validation_dataset=types.TuningValidationDataset(gcs_uri=args.validation_uri),
        epoch_count=args.epochs,
        adapter_size=ADAPTERS[args.adapter_size] if args.adapter_size else None,
        learning_rate_multiplier=args.learning_rate_multiplier,
    )
    job = client(args).tunings.tune(base_model=args.base_model,
                                    training_dataset=types.TuningDataset(gcs_uri=args.train_uri), config=config)
    show(job, args.project)
    print(f"\nCheck progress with: tune_gemini.py --project {args.project} --location {args.location} "
          f"--status {job.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
