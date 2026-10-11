#!/usr/bin/env python3
"""Upload prediction files from the project bucket to an existing Zenodo draft.

Why this runs here rather than on a laptop: the round trip from southern Africa to Zenodo
in Geneva is ~220 ms, which holds a single TCP stream to roughly 164 KB/s regardless of the
line speed. A 650 MB file is then a 70-minute PUT that has to survive without dropping, and
in practice it did not. The predictions already live on this bucket, and this datacentre has
a short, stable path to Europe, so the laptop is simply taken out of the loop.

The Zenodo token is read from the private inputs bucket at runtime. It is deliberately not
in the manifest, the image or the repository: the manifest is committed, and a token in git
is a token to revoke.

    python zenodo_from_bucket.py --deposition-id 23291085
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import requests

ZENODO = "https://zenodo.org"
OUTPUTS_BUCKET = "dtu-denovo-s-2e6da747d6d34f62-outputs"
INPUTS_BUCKET = "dtu-denovo-s-2e6da747d6d34f62-inputs"
TOKEN_KEY = "zenodo/production_token"

# mode -> (experiment id, output directory) on the outputs bucket.
RUNS = {
    "greedy": ("5e571fbd-3742-4df4-b6e3-0eb0ecaa95af", "instanovo_v1_2_2_greedy"),
    "greedy_refined": ("ca6da1fc-a334-40f9-9026-9815f84bb405", "instanovo_v1_2_2_greedy_refined"),
    "beam10": ("60440cf5-886e-402a-8f0d-c510782f3110", "instanovo_v1_2_2_beam10"),
    "beam10_refined": ("181b4ec2-4e42-488f-870b-03d50bba9e37", "instanovo_v1_2_2_beam10_refined"),
    "knapsack_beam10": ("b0c83be5-4bd4-4754-8e2a-1c13403df172", "instanovo_v1_2_2_knapsack_beam10"),
    "knapsack_beam10_refined": (
        "f1af77d5-2f8f-47ec-b07b-c49225905994",
        "instanovo_v1_2_2_knapsack_beam10_refined",
    ),
    "diffusion_only": ("013f843b-2624-4a80-8cee-ccaacc1a0342", "instanovo_v1_2_2_diffusion_only"),
}
SAMPLE = "nine_species_balanced_De_Novo"

TRANSIENT = (
    requests.exceptions.SSLError,
    requests.exceptions.ConnectionError,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.Timeout,
)
MAX_ATTEMPTS = 5


def s3():
    """An s3fs handle using the credentials and endpoint the platform provides."""
    import s3fs

    endpoint = (
        os.environ.get("AWS_ENDPOINT_URL_S3")
        or os.environ.get("AWS_ENDPOINT_URL")
        or os.environ.get("S3_ENDPOINT")
    )
    return s3fs.S3FileSystem(
        key=os.environ.get("AWS_ACCESS_KEY_ID"),
        secret=os.environ.get("AWS_SECRET_ACCESS_KEY"),
        token=os.environ.get("AWS_SESSION_TOKEN"),
        client_kwargs={"endpoint_url": endpoint} if endpoint else {},
    )


def read_token(fs) -> str:
    """The Zenodo token, from the private inputs bucket. Never logged."""
    with fs.open(f"{INPUTS_BUCKET}/{TOKEN_KEY}", "rb") as handle:
        token = handle.read().decode().strip()
    if not token:
        raise SystemExit(f"token at s3://{INPUTS_BUCKET}/{TOKEN_KEY} is empty")
    return token


def md5(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 - matching Zenodo's reported checksum
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def put_with_retry(session: requests.Session, url: str, path: Path, key: str) -> None:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with path.open("rb") as handle:
                response = session.put(url, data=handle, timeout=(30, 1800))
        except TRANSIENT as error:
            if attempt == MAX_ATTEMPTS:
                raise SystemExit(f"{key}: failed after {MAX_ATTEMPTS} attempts: {error}")
            wait = min(60, 5 * 2 ** (attempt - 1))
            print(f"    attempt {attempt} dropped ({type(error).__name__}); retry in {wait}s", flush=True)
            time.sleep(wait)
            continue
        if response.ok:
            return
        if response.status_code < 500 or attempt == MAX_ATTEMPTS:
            raise SystemExit(f"{key}: HTTP {response.status_code} {response.text[:300]}")
        wait = min(60, 5 * 2 ** (attempt - 1))
        print(f"    attempt {attempt} HTTP {response.status_code}; retry in {wait}s", flush=True)
        time.sleep(wait)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deposition-id", required=True)
    parser.add_argument("--work-dir", default="/workspace/zenodo_staging")
    args = parser.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    fs = s3()
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {read_token(fs)}"

    draft = session.get(f"{ZENODO}/api/deposit/depositions/{args.deposition_id}")
    draft.raise_for_status()
    draft = draft.json()
    bucket = draft["links"]["bucket"]
    existing = {
        entry["filename"]: entry.get("checksum", "").replace("md5:", "")
        for entry in draft.get("files", [])
    }
    print(f"draft {args.deposition_id}: {len(existing)} files already present", flush=True)

    for mode, (experiment, directory) in RUNS.items():
        key = f"predictions_instanovo_v1_2_2_{mode}.csv.gz"
        if key in existing:
            print(f"= {key} already uploaded", flush=True)
            continue

        remote = (
            f"{OUTPUTS_BUCKET}/output/{experiment}/{directory}/runs/{mode}"
            f"/samples/{SAMPLE}/raw_predictions.csv"
        )
        local = work / f"{mode}.csv"
        gz = work / key

        print(f"+ {mode}: fetching from bucket", flush=True)
        started = time.monotonic()
        fs.get(remote, str(local))
        print(f"  fetched {local.stat().st_size / 1024**2:,.0f} MB in "
              f"{time.monotonic() - started:,.0f}s", flush=True)

        # Gzip here rather than shipping the raw CSV: it is what the deposit documents, and
        # it cuts roughly 3x off what has to cross the wire to Zenodo.
        import gzip
        import shutil

        started = time.monotonic()
        with local.open("rb") as src, gzip.open(gz, "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
        local.unlink()
        print(f"  compressed to {gz.stat().st_size / 1024**2:,.0f} MB in "
              f"{time.monotonic() - started:,.0f}s", flush=True)

        started = time.monotonic()
        put_with_retry(session, f"{bucket}/{key}", gz, key)
        elapsed = max(time.monotonic() - started, 1e-6)
        print(f"  uploaded in {elapsed:,.0f}s "
              f"({gz.stat().st_size / 1024**2 / elapsed:,.2f} MB/s)", flush=True)
        gz.unlink()

    final = session.get(f"{ZENODO}/api/deposit/depositions/{args.deposition_id}").json()
    print(f"\ndraft now holds {len(final.get('files', []))} files", flush=True)
    print("not published: review the draft and publish separately", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
