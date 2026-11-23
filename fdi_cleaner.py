
import csv
import os
import re
import pandas as pd

INPUT_FILE = (
    "fdi_processed/"
    "fdi_2000_2023_page_2_table_1.csv"
)

OUTPUT_DIR = "fdi_cleaned"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def number(value):
    """Convert comma-formatted financial values to numbers."""
    value = str(value).strip().replace(",", "").replace("%", "")

    if value in ("", "-", "—"):
        return None

    try:
        return float(value)
    except ValueError:
        return None


def process_country_table():

    with open(INPUT_FILE, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))

    # Locate the actual header row.
    header_index = next(
        i for i, row in enumerate(rows)
        if len(row) > 1 and row[0].strip().lower() == "rank"
        and row[1].strip().lower() == "country"
    )

    records = []
    i = header_index + 1

    while i < len(rows):

        row = rows[i]

        if len(row) < 3:
            i += 1
            continue

        rank = row[0].strip()
        country = row[1].strip()
        unit = row[2].strip().lower()

        # Each country has a Rupees Crores row,
        # followed by a USD Million row.
        if not rank.isdigit() or not country:
            i += 1
            continue

        if "rupees" not in unit:
            i += 1
            continue

        rupee_values = row[3:7]

        usd_values = []
        share = None

        if i + 1 < len(rows):
            next_row = rows[i + 1]

            if (
                len(next_row) >= 3
                and "usd" in next_row[2].strip().lower()
            ):
                usd_values = next_row[3:7]

                if len(next_row) > 7:
                    share = next_row[7].strip()

                i += 1

        # Pad missing values instead of shifting columns.
        rupee_values = (rupee_values + [""] * 4)[:4]
        usd_values = (usd_values + [""] * 4)[:4]

        records.append({
            "rank": int(rank),
            "country": country,
            "2021_22_inr_crore": number(rupee_values[0]),
            "2022_23_inr_crore": number(rupee_values[1]),
            "2023_24_inr_crore": number(rupee_values[2]),
            "cumulative_inr_crore": number(rupee_values[3]),
            "2021_22_usd_million": number(usd_values[0]),
            "2022_23_usd_million": number(usd_values[1]),
            "2023_24_usd_million": number(usd_values[2]),
            "cumulative_usd_million": number(usd_values[3]),
            "share_percent": number(share)
        })

        i += 1

    result = pd.DataFrame(records)

    output_file = os.path.join(
        OUTPUT_DIR,
        "country_fdi_2000_2023.csv"
    )

    result.to_csv(output_file, index=False)

    print("\nCOUNTRY FDI DATA RECONSTRUCTED")
    print(result.head(10).to_string(index=False))
    print(f"\nCountries extracted: {len(result)}")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    process_country_table()
