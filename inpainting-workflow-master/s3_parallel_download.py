#!/usr/bin/env -S uv run --with boto3 --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["boto3"]
# ///
import argparse
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
from botocore.config import Config

CLIENT_CONFIG = Config(retries={"max_attempts": 10, "mode": "standard"})
_local = threading.local()


def client():
    if not hasattr(_local, "s3"):
        _local.s3 = boto3.session.Session().client("s3", config=CLIENT_CONFIG)
    return _local.s3


def list_s3_objects(bucket: str, prefix: str) -> list[tuple[str, int]]:
    paginator = client().get_paginator("list_objects_v2")
    objects = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            objects.append((obj["Key"], obj["Size"]))
    return objects


def download_file(args_tuple):
    bucket, key, size, dest_dir, rank, total = args_tuple
    filename = os.path.basename(key)
    dest_path = os.path.join(dest_dir, filename)
    if os.path.isfile(dest_path) and os.path.getsize(dest_path) == size:
        print(f"[{rank}/{total}] Already present: {filename}")
        return filename
    client().download_file(bucket, key, dest_path)
    print(f"[{rank}/{total}] Downloaded: {filename}")
    return filename


def run_round(tasks, workers, attempt, attempts):
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(download_file, task): task for task in tasks}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                task = futures[future]
                failed.append(task)
                print(f"ERROR downloading {task[1]} (attempt {attempt}/{attempts}): {e}")
    return failed


def main():
    parser = argparse.ArgumentParser(description="Parallel S3 image downloader")
    parser.add_argument("--bucket", default="pano-bkp", help="S3 bucket name")
    parser.add_argument(
        "--prefix",
        nargs="+",
        required=True,
        help="S3 prefix(es)/path(s). Pass as space-separated values.",
    )
    parser.add_argument(
        "--dest", default="/workspace/imgs", help="Local destination root"
    )
    parser.add_argument(
        "--every", type=int, default=3, help="Download every Nth file (default: 3)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=100,
        help="Parallel download workers (default: 50)",
    )
    parser.add_argument(
        "--attempts",
        type=int,
        default=6,
        help="Rounds of retries for files that fail to download (default: 6)",
    )
    parser.add_argument(
        "--max-missing",
        type=int,
        default=0,
        help="Files per prefix allowed to stay undownloadable; they are skipped and listed in <dest>.missing_sources.txt (default: 0)",
    )
    args = parser.parse_args()

    missing_total = 0
    for prefix in args.prefix:
        parts = prefix.rstrip("/").split("/")
        if len(parts) >= 2:
            folder_name = parts[-2] + "_" + parts[-1]
        else:
            folder_name = parts[-1]
        dest_dir = os.path.join(args.dest, folder_name)
        os.makedirs(dest_dir, exist_ok=True)

        print(f"Listing s3://{args.bucket}/{prefix} ...")
        objects = list_s3_objects(args.bucket, prefix)
        print(f"Found {len(objects)} objects")

        every_nth = objects[:: args.every]
        print(f"Downloading every {args.every}th file: {len(every_nth)} files")

        pending = [
            (args.bucket, key, size, dest_dir, i + 1, len(every_nth))
            for i, (key, size) in enumerate(every_nth)
        ]
        workers = args.workers
        for attempt in range(1, args.attempts + 1):
            pending = run_round(pending, workers, attempt, args.attempts)
            if not pending:
                break
            if attempt < args.attempts:
                wait = min(60, 10 * attempt)
                workers = max(1, min(workers, len(pending), 4))
                print(f"Retrying {len(pending)} failed file(s) in {wait}s with {workers} workers")
                time.sleep(wait)

        if pending:
            for task in pending:
                partial = os.path.join(dest_dir, os.path.basename(task[1]))
                if os.path.isfile(partial) and os.path.getsize(partial) != task[2]:
                    os.remove(partial)
            if len(pending) <= args.max_missing:
                with open(dest_dir.rstrip("/") + ".missing_sources.txt", "w") as fh:
                    fh.writelines(f"s3://{args.bucket}/{task[1]}\n" for task in pending)
                print(
                    f"SKIPPED: {len(pending)} of {len(every_nth)} files could not be downloaded "
                    f"from s3://{args.bucket}/{prefix} (within --max-missing {args.max_missing})"
                )
            else:
                missing_total += len(pending)
                print(
                    f"FAILED: {len(pending)} of {len(every_nth)} files could not be downloaded "
                    f"from s3://{args.bucket}/{prefix}"
                )
        print(f"\nDone. Files saved to {dest_dir}")

    if missing_total:
        sys.exit(1)


if __name__ == "__main__":
    main()
