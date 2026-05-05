"""Build a residue-level labeled dataset from the disprot xlsx.

Pipeline :
  1. Load `data/raw/B_tech_project___2_.xlsx`.
  2. Deduplicate exact (UniProt, IDR_sequence) rows.
  3. Group by UniProt ID → list of IDR sequences per protein.
  4. Fetch each protein's full sequence from UniProt (cached to disk).
  5. For each protein, build a 0/1 label string the same length as the full
     sequence: 1 at every residue covered by any IDR, 0 elsewhere.
  6. Log every IDR that couldn't be located in its parent sequence (UniProt may
     have updated since the prof built the sheet).
  7. Write `data/processed/labeled_dataset.csv` and `data/stats.json`.

Outputs:
  - data/processed/labeled_dataset.csv  (one row per protein kept)
  - data/processed/missing_idrs.csv     (audit trail of IDRs we couldn't place)
  - data/stats.json                     (numbers for the thesis "Dataset" chapter)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.uniprot import extract_basic_info, fetch_protein
from src.utils import PROJECT_ROOT, set_seed, setup_logging

RAW_XLSX = PROJECT_ROOT / "data" / "raw" / "B_tech_project___2_.xlsx"
OUT_CSV = PROJECT_ROOT / "data" / "processed" / "labeled_dataset.csv"
MISSING_CSV = PROJECT_ROOT / "data" / "processed" / "missing_idrs.csv"
STATS_JSON = PROJECT_ROOT / "data" / "stats.json"


def find_all_occurrences(haystack: str, needle: str) -> list[int]:
    """Return every 0-based start index of `needle` in `haystack`. Empty if none."""
    if not needle:
        return []
    starts: list[int] = []
    pos = haystack.find(needle)
    while pos != -1:
        starts.append(pos)
        pos = haystack.find(needle, pos + 1)
    return starts


def main() -> None:
    set_seed()
    log = setup_logging("build_dataset", log_file="01_build_dataset.log")

    # --- 1. Load raw xlsx -----------------------------------------------------
    log.info("Reading %s", RAW_XLSX)
    raw = pd.read_excel(RAW_XLSX)
    log.info("Raw rows: %d, columns: %s", len(raw), list(raw.columns))

    # The prof's columns are 'Uniprot' and 'IDR_sequence'
    raw.columns = [c.strip() for c in raw.columns]
    if "Uniprot" not in raw.columns or "IDR_sequence" not in raw.columns:
        raise ValueError(f"Expected columns 'Uniprot' and 'IDR_sequence', got: {list(raw.columns)}")

    raw["Uniprot"] = raw["Uniprot"].astype(str).str.strip().str.upper()
    raw["IDR_sequence"] = raw["IDR_sequence"].astype(str).str.strip().str.upper()

    before = len(raw)
    dedup = raw.drop_duplicates(subset=["Uniprot", "IDR_sequence"]).reset_index(drop=True)
    log.info("After dedup: %d rows (dropped %d duplicates)", len(dedup), before - len(dedup))

    # --- Group by UniProt --------------------------------------------------
    grouped: dict[str, list[str]] = defaultdict(list)
    for _, row in dedup.iterrows():
        grouped[row["Uniprot"]].append(row["IDR_sequence"])
    log.info("Unique UniProt IDs: %d", len(grouped))

    # --- Fetch sequences and build label arrays ------------------------
    rows: list[dict] = []
    missing_idrs: list[dict] = []
    api_failures: list[str] = []

    for uniprot_id, idr_list in tqdm(grouped.items(), desc="proteins"):
        payload = fetch_protein(uniprot_id)
        if payload is None:
            log.warning("UniProt fetch failed for %s — skipping", uniprot_id)
            api_failures.append(uniprot_id)
            continue

        info = extract_basic_info(payload)
        full_seq = info["sequence"]
        if not full_seq:
            log.warning("Empty sequence for %s — skipping", uniprot_id)
            api_failures.append(uniprot_id)
            continue

        labels = [0] * len(full_seq)
        found_count = 0
        missing_count = 0

        for idr in idr_list:
            occurrences = find_all_occurrences(full_seq, idr)
            if not occurrences:
                missing_count += 1
                missing_idrs.append(
                    {
                        "uniprot_id": uniprot_id,
                        "idr_sequence": idr,
                        "idr_length": len(idr),
                        "reason": "not_found_in_full_sequence",
                    }
                )
                continue
            found_count += 1
            for start in occurrences:
                # 0-based slicing: residues [start, start+len(idr)) are disordered.
                for i in range(start, start + len(idr)):
                    labels[i] = 1

        rows.append(
            {
                "uniprot_id": uniprot_id,
                "name": info["name"],
                "organism": info["organism"],
                "length": len(full_seq),
                "full_sequence": full_seq,
                "disorder_labels": "".join(str(b) for b in labels),
                "num_idrs_total": len(idr_list),
                "num_idrs_found": found_count,
                "num_idrs_missing": missing_count,
                "pct_disordered": round(100.0 * sum(labels) / len(labels), 2),
            }
        )

    log.info(
        "Processed: %d proteins kept, %d API failures, %d IDRs unplaceable",
        len(rows), len(api_failures), len(missing_idrs),
    )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    log.info("Wrote %s (%d rows)", OUT_CSV, len(df))

    pd.DataFrame(missing_idrs).to_csv(MISSING_CSV, index=False)
    log.info("Wrote %s (%d rows)", MISSING_CSV, len(missing_idrs))

    # --- Stats for the thesis ---------------------------------------------
    total_residues = int(df["length"].sum())
    total_disordered = int(df["disorder_labels"].apply(lambda s: s.count("1")).sum())

    stats = {
        "raw_rows": int(before),
        "rows_after_dedup": int(len(dedup)),
        "unique_uniprot_ids_in_xlsx": int(len(grouped)),
        "proteins_kept": int(len(df)),
        "api_failures": api_failures,
        "total_residues": total_residues,
        "total_disordered_residues": total_disordered,
        "pct_disordered_overall": round(100.0 * total_disordered / total_residues, 2)
        if total_residues
        else 0.0,
        "protein_length": {
            "min": int(df["length"].min()),
            "median": int(df["length"].median()),
            "mean": round(float(df["length"].mean()), 1),
            "max": int(df["length"].max()),
        },
        "idrs_per_protein": {
            "min": int(df["num_idrs_total"].min()),
            "median": int(df["num_idrs_total"].median()),
            "mean": round(float(df["num_idrs_total"].mean()), 1),
            "max": int(df["num_idrs_total"].max()),
        },
        "idrs_unplaceable_total": int(len(missing_idrs)),
        "proteins_with_any_missing_idr": int((df["num_idrs_missing"] > 0).sum()),
    }
    with STATS_JSON.open("w") as f:
        json.dump(stats, f, indent=2)
    log.info("Wrote %s", STATS_JSON)

    log.info("=" * 60)
    log.info("DATASET SUMMARY")
    log.info("Proteins kept:        %d", stats["proteins_kept"])
    log.info("Total residues:       %d", stats["total_residues"])
    log.info("Disordered overall:   %.2f%%", stats["pct_disordered_overall"])
    log.info("Length min/med/max:   %d / %d / %d",
             stats["protein_length"]["min"],
             stats["protein_length"]["median"],
             stats["protein_length"]["max"])
    log.info("IDRs unplaceable:     %d (in %d proteins)",
             stats["idrs_unplaceable_total"],
             stats["proteins_with_any_missing_idr"])
    log.info("API failures:         %d", len(api_failures))
    log.info("=" * 60)


if __name__ == "__main__":
    main()
