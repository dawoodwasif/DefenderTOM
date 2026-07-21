#!/usr/bin/env python3
"""Simple dataset downloader with configurable sources.

This helper is intentionally minimal: populate DATA_SOURCES with real URLs
or set environment variables to provide authenticated download endpoints.
"""
import argparse
import os
import sys
from pathlib import Path
import shutil
import urllib.request


def load_dotenv(dotenv_path: Path):
    data = {}
    if not dotenv_path.exists():
        return data
    for line in dotenv_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if '=' in line:
            k, v = line.split('=', 1)
            data[k.strip()] = v.strip().strip('"')
    return data


# Default sources; will be overridden by env vars or .env file
DEFAULT_SOURCES = {
    'can_defender': 'https://example.org/can_defender.zip',
    'enterprise': 'https://example.org/enterprise.zip',
    'ics_grid': 'https://example.org/ics_grid.zip',
}


def build_data_sources():
    # order of precedence: explicit env vars > .env file > defaults
    # check for .env in docs/environment then repo root
    repo_root = Path(__file__).resolve().parents[3]
    dotenv_candidates = [Path(repo_root) / '.env', Path(__file__).resolve().parents[1] / '.env']
    env_data = {}
    for p in dotenv_candidates:
        env_data.update(load_dotenv(p))

    sources = {}
    for key in DEFAULT_SOURCES:
        env_key = key.upper() + '_URL' if not key.endswith('_url') else key.upper()
        # check environment variables
        sources[key] = os.environ.get(env_key) or env_data.get(env_key) or DEFAULT_SOURCES[key]
    return sources


DATA_SOURCES = build_data_sources()


def download(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest}")
    try:
        urllib.request.urlretrieve(url, dest)
    except Exception as e:
        print(f"Download failed: {e}")
        sys.exit(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=list(DATA_SOURCES.keys()))
    p.add_argument('--out', required=True)
    p.add_argument('--url', required=False, help='Override dataset URL for this run')
    args = p.parse_args()

    url = args.url or DATA_SOURCES.get(args.dataset)
    if not url:
        print('No URL available for dataset', args.dataset)
        sys.exit(2)

    out = Path(args.out)
    out = out if out.suffix else out.with_suffix('.zip')
    download(url, out)
    print('Download complete. Use prepare_dataset.py to extract and normalize files.')


if __name__ == '__main__':
    main()
