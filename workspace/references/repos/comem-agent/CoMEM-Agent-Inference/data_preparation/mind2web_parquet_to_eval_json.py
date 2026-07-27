#!/usr/bin/env python3
"""Convert Multimodal-Mind2Web parquet shards into minimal eval JSON files.

The current Mind2Web runner expects files under:
  Mind2Web/evaluation_data/<domain>/*.json
with at least these keys:
  - task_id
  - intent
  - start_url

This script generates three folders:
  - test_website
  - test_domain_Info
  - test_domain_Service

Input parquet split mapping:
  - data/test_website-*.parquet -> test_website
  - data/test_domain-*.parquet  -> split by `domain` field into
      test_domain_Info / test_domain_Service
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict
from typing import Dict, Iterable, List

import pandas as pd


def normalize_start_url(website: str) -> str:
    """Best-effort URL construction from Mind2Web `website` field.

    The parquet dataset does not provide direct start_url in this repo's JSON format,
    so we create a deterministic URL guess for smoke testing.
    """
    site = (website or "").strip().lower()
    if not site:
        return "https://example.com"

    if site.startswith("http://") or site.startswith("https://"):
        return site

    # Known aliases seen in Mind2Web-like labels.
    aliases = {
        "usps": "https://www.usps.com",
        "wikipedia": "https://www.wikipedia.org",
        "github": "https://github.com",
    }
    if site in aliases:
        return aliases[site]

    # If already domain-ish, just prepend scheme.
    if "." in site:
        return f"https://{site}"

    # Fallback: common public domain pattern.
    safe = re.sub(r"[^a-z0-9-]", "", site)
    if not safe:
        return "https://example.com"
    return f"https://www.{safe}.com"


def _read_shards(paths: Iterable[str]) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for p in sorted(paths):
        frames.append(
            pd.read_parquet(
                p,
                columns=["annotation_id", "confirmed_task", "website", "domain", "subdomain"],
            )
        )
    if not frames:
        return pd.DataFrame(columns=["annotation_id", "confirmed_task", "website", "domain", "subdomain"])
    return pd.concat(frames, ignore_index=True)


def _dedup_by_task(df: pd.DataFrame) -> pd.DataFrame:
    # One row per task (annotation_id). Keep first observed metadata.
    if df.empty:
        return df
    return (
        df.dropna(subset=["annotation_id", "confirmed_task"])
        .drop_duplicates(subset=["annotation_id"], keep="first")
        .reset_index(drop=True)
    )


def _write_eval_jsons(df: pd.DataFrame, out_dir: str) -> int:
    os.makedirs(out_dir, exist_ok=True)
    count = 0
    for i, row in enumerate(df.itertuples(index=False), start=1):
        intent = str(getattr(row, "confirmed_task", "")).strip()
        if not intent:
            continue

        website = str(getattr(row, "website", "")).strip()
        domain = str(getattr(row, "domain", "")).strip()
        subdomain = str(getattr(row, "subdomain", "")).strip()
        annotation_id = str(getattr(row, "annotation_id", "")).strip()

        item = {
            "task_id": i,
            "intent": intent,
            "start_url": normalize_start_url(website),
            "annotation_id": annotation_id,
            "website": website,
            "domain": domain,
            "subdomain": subdomain,
            "source": "osunlp/Multimodal-Mind2Web",
        }

        out_path = os.path.join(out_dir, f"{i}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(item, f, ensure_ascii=False, indent=2)
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Mind2Web parquet to eval JSONs")
    parser.add_argument(
        "--parquet-root",
        type=str,
        default="Multimodal-Mind2Web/data",
        help="Directory containing test_domain/test_website parquet shards",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="Mind2Web/evaluation_data",
        help="Output root for generated JSON configs",
    )
    args = parser.parse_args()

    test_website_paths = glob.glob(os.path.join(args.parquet_root, "test_website-*.parquet"))
    test_domain_paths = glob.glob(os.path.join(args.parquet_root, "test_domain-*.parquet"))

    if not test_website_paths and not test_domain_paths:
        raise FileNotFoundError(
            f"No parquet files found under {args.parquet_root}. "
            "Expected test_website-*.parquet and/or test_domain-*.parquet"
        )

    summary: Dict[str, int] = defaultdict(int)

    # test_website -> one folder directly
    if test_website_paths:
        df_website = _dedup_by_task(_read_shards(test_website_paths))
        out_dir = os.path.join(args.output_root, "test_website")
        summary["test_website"] = _write_eval_jsons(df_website, out_dir)

    # test_domain -> split by domain label
    if test_domain_paths:
        df_domain = _dedup_by_task(_read_shards(test_domain_paths))
        df_info = df_domain[df_domain["domain"].astype(str).str.lower() == "info"].reset_index(drop=True)
        df_service = df_domain[df_domain["domain"].astype(str).str.lower() == "service"].reset_index(drop=True)

        out_info = os.path.join(args.output_root, "test_domain_Info")
        out_service = os.path.join(args.output_root, "test_domain_Service")
        summary["test_domain_Info"] = _write_eval_jsons(df_info, out_info)
        summary["test_domain_Service"] = _write_eval_jsons(df_service, out_service)

    print("Conversion complete:")
    for k in ["test_website", "test_domain_Info", "test_domain_Service"]:
        if k in summary:
            print(f"  {k}: {summary[k]} tasks")


if __name__ == "__main__":
    main()
