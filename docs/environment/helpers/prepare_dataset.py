#!/usr/bin/env python3
"""Prepare dataset archives: extract and move files into a normalized layout.

This script handles local zip/tar archives and extracts them into the
processed output directory. It performs minimal normalization: lowercasing
filenames and ensuring consistent directory structure.
"""
import argparse
from pathlib import Path
import shutil
import zipfile
import tarfile
import sys


def extract_archive(src: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(src):
        with zipfile.ZipFile(src, 'r') as z:
            z.extractall(dest)
    elif tarfile.is_tarfile(src):
        with tarfile.open(src, 'r:*') as t:
            t.extractall(dest)
    else:
        raise RuntimeError(f'Unsupported archive type: {src}')


def normalize_files(root: Path):
    for p in list(root.rglob('*')):
        if p.is_file():
            new_name = p.name.lower()
            if new_name != p.name:
                p.rename(p.with_name(new_name))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--in', dest='in_dir', required=True)
    p.add_argument('--out', dest='out_dir', required=True)
    args = p.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # If input is a single archive file
    if in_dir.is_file():
        extract_archive(in_dir, out_dir)
    else:
        # iterate over archives inside the input directory
        for archive in sorted(in_dir.iterdir()):
            if archive.is_file():
                try:
                    extract_archive(archive, out_dir)
                except Exception:
                    # Not an archive, try copying
                    shutil.copy(archive, out_dir / archive.name)

    # Normalize filenames
    normalize_files(out_dir)
    print('Preparation complete: outputs in', out_dir)


if __name__ == '__main__':
    main()
