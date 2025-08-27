"""
Download script for the Zomato dataset (or any Google Drive file).

Examples:
  python download_zomato_dataset.py \
    --id ID \
    --outdir src/data

  python download_zomato_dataset.py \
    --url url_from_env

Notes:
- Requires the 'gdown' package.
- By default, downloads a zip to 'src/data/zomato.zip', extracts it, and removes the zip.
"""

import argparse
import os
import sys
import zipfile
from pathlib import Path
from typing import Optional, Dict, Union

from dotenv import load_dotenv



def get_env_bool(name: str, default: Optional[bool] = None) -> Optional[bool]:
    val = os.getenv(name)
    if val is None:
        return default
    val_lower = val.strip().lower()
    if val_lower in {"1", "true", "yes", "y", "on"}:
        return True
    if val_lower in {"0", "false", "no", "n", "off"}:
        return False
    return default


def parse_args(env_defaults: Dict[str, Union[str, bool, None]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and extract a Google Drive-hosted zip archive.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = parser.add_mutually_exclusive_group()
    src.add_argument(
        "--url",
        type=str,
        default=env_defaults.get("url"),
        help="Google Drive share URL to download",
    )
    src.add_argument(
        "--id",
        type=str,
        default=env_defaults.get("id"),
        help="Google Drive file ID to download (alternative to --url)",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=(env_defaults.get("outdir") or "src/data"),
        help="Directory to store the downloaded zip and extracted contents",
    )
    parser.add_argument(
        "--zip-name",
        type=str,
        default=(env_defaults.get("zip_name") or "zomato.zip"),
        help="Filename to save the downloaded zip as",
    )
    parser.add_argument(
        "--csv-name",
        type=str,
        default=os.getenv("DOWNLOAD_ZOMATO_DATASET_CSV_NAME", "zomato.csv"),
        help="When the downloaded file is a CSV, save/move it as this filename inside outdir",
    )
    parser.add_argument(
        "--expect",
        type=str,
        choices=["auto", "zip", "csv"],
        default=os.getenv("DOWNLOAD_ZOMATO_DATASET_EXPECT", "auto"),
        help="Expected file type. If 'zip', will error if not a zip. If 'csv', will error if not a CSV. 'auto' will detect and proceed.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=int(os.getenv("DOWNLOAD_ZOMATO_DATASET_RETRIES", "0")),
        help="Number of retry attempts for download on failure",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep the downloaded zip file after extraction",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing zip file if present",
    )
    args = parser.parse_args()

    # Apply env defaults for boolean flags if not provided on CLI
    if not args.keep_zip and bool(env_defaults.get("keep_zip")):
        args.keep_zip = True
    if not args.overwrite and bool(env_defaults.get("overwrite")):
        args.overwrite = True

    # Support DOWNLOAD_ZOMATO_DATASET_PATH by splitting into outdir and zip-name if provided
    env_zip_path = env_defaults.get("zip_path")
    if env_zip_path and (args.zip_name == (env_defaults.get("zip_name") or "zomato.zip")) and (
        args.outdir == (env_defaults.get("outdir") or "src/data")
    ):
        zp = Path(str(env_zip_path))
        if zp.parent.as_posix() not in {".", ""}:
            args.outdir = str(zp.parent)
        if zp.name:
            args.zip_name = zp.name

    return args


def build_url(file_id: Optional[str], url: Optional[str]) -> str:
    if url:
        return url
    if file_id:
        return f"https://drive.google.com/uc?id={file_id}"
    # No default URL to avoid embedding sensitive links
    return ""


def main() -> int:
    # Load environment from .env if present
    load_dotenv()

    # Allow env variable to disable the download when set false
    gate = os.getenv("DOWNLOAD_ZOMATO_DATASET")
    if gate is None:
        # Support the typo variant present in .env if used
        gate = os.getenv("DOWLOAD_ZOMATO_DATASET")
    if gate is not None and not get_env_bool("DOWNLOAD_ZOMATO_DATASET", get_env_bool("DOWLOAD_ZOMATO_DATASET", True)):
        print("Download disabled by environment flag DOWNLOAD_ZOMATO_DATASET/DOWLOAD_ZOMATO_DATASET.")
        return 0

    env_defaults = {
        "url": os.getenv("DOWNLOAD_ZOMATO_DATASET_URL"),
        "id": os.getenv("DOWNLOAD_ZOMATO_DATASET_ID"),
        "outdir": os.getenv("DOWNLOAD_ZOMATO_DATASET_OUTDIR"),
        "zip_name": os.getenv("DOWNLOAD_ZOMATO_DATASET_ZIP_NAME"),
        "zip_path": os.getenv("DOWNLOAD_ZOMATO_DATASET_PATH"),
        "keep_zip": get_env_bool("DOWNLOAD_ZOMATO_DATASET_KEEP_ZIP", None),
        "overwrite": get_env_bool("DOWNLOAD_ZOMATO_DATASET_OVERWRITE", None),
    }

    args = parse_args(env_defaults)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    zip_path = outdir / args.zip_name
    url = build_url(args.id, args.url)

    if not url:
        print(
            "No URL or ID provided. Set DOWNLOAD_ZOMATO_DATASET_URL or DOWNLOAD_ZOMATO_DATASET_ID in .env, or pass --url/--id.",
            file=sys.stderr,
        )
        return 5

    if zip_path.exists() and not args.overwrite:
        print(f"Zip already exists at {zip_path}. Use --overwrite to re-download.")
    else:
        attempt = 0
        while True:
            try:
                print(f"Downloading from: {url}")
                # Lazy import so `--help` works without gdown installed
                import gdown  # type: ignore

                # fuzzy=True lets gdown parse various Google Drive URL formats
                gdown.download(url, str(zip_path), quiet=False, fuzzy=True)
                break
            except Exception as e:
                attempt += 1
                if attempt > max(args.retries, 0):
                    print(f"Error during download: {e}", file=sys.stderr)
                    return 1
                else:
                    print(f"Retry {attempt}/{args.retries} after error: {e}")

    # Detect file type (zip/csv/html/unknown)
    def detect_file_type(path: Path) -> str:
        try:
            if zipfile.is_zipfile(path):
                return "zip"
        except Exception:
            pass
        try:
            with open(path, "rb") as f:
                head = f.read(8192)
            head_lower = head.lower()
            # HTML detection (Drive interstitials)
            if head_lower.startswith(b"<!doctype html") or head_lower.startswith(b"<html"):
                return "html"
            # crude CSV heuristic: text-ish with commas and newlines
            textish = all((32 <= b <= 126) or b in (9, 10, 13) for b in head)
            if (path.suffix.lower() == ".csv") or (textish and b"," in head and b"\n" in head):
                return "csv"
        except Exception:
            return "unknown"
        return "unknown"

    ftype = detect_file_type(zip_path)

    # Validate against expectation
    if args.expect == "zip" and ftype != "zip":
        print(f"Downloaded file is not a zip as expected: detected '{ftype}'.", file=sys.stderr)
        return 6
    if args.expect == "csv" and ftype != "csv":
        print(f"Downloaded file is not a CSV as expected: detected '{ftype}'.", file=sys.stderr)
        return 6

    # Handle according to detected type
    if ftype == "zip":
        try:
            print(f"Extracting {zip_path} to {outdir} ...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(outdir)
        except zipfile.BadZipFile:
            print(
                f"Downloaded file is not a valid zip: {zip_path}.",
                file=sys.stderr,
            )
            return 2
        except FileNotFoundError:
            print(f"Zip file not found at {zip_path}.", file=sys.stderr)
            return 3
        except Exception as e:
            print(f"Error during extraction: {e}", file=sys.stderr)
            return 4
    elif ftype == "csv":
        try:
            csv_target = outdir / args.csv_name
            if csv_target.resolve() != zip_path.resolve():
                # Move/rename the downloaded file to the target csv name
                if csv_target.exists() and not args.overwrite:
                    print(f"CSV already exists at {csv_target}. Use --overwrite to replace.")
                    return 0
                zip_path.replace(csv_target)
                print(f"Saved CSV to {csv_target}")
            else:
                print(f"CSV saved to {csv_target}")
        except Exception as e:
            print(f"Error handling CSV file: {e}", file=sys.stderr)
            return 4
    elif ftype == "html":
        print(
            "Downloaded file appears to be HTML (likely a Drive interstitial or permission page). "
            "Ensure the link/ID is publicly accessible or try downloading manually and placing the file under src/data.",
            file=sys.stderr,
        )
        return 7
    else:
        print(
            f"Downloaded file type is unknown. Path: {zip_path}. "
            "If this is a CSV, set --expect csv or rename to .csv, or place it under src/data.",
            file=sys.stderr,
        )
        return 6

    # Cleanup
    if ftype == "zip" and not args.keep_zip:
        try:
            os.remove(zip_path)
            print(f"Removed zip: {zip_path}")
        except OSError as e:
            print(f"Warning: failed to remove zip {zip_path}: {e}", file=sys.stderr)

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
