
import csv
import os
import pandas as pd

SOURCE = "fdi_processed"
OUTPUT = "fdi_cleaned"

os.makedirs(OUTPUT, exist_ok=True)

TABLES = {
    "country": "fdi_2000_2023_page_2_table_1.csv",
    "sector": "fdi_2000_2023_page_3_table_1.csv",
    "state": "fdi_2000_2023_page_4_table_1.csv"
}


def to_number(value):
    value = str(value).strip().replace(",", "").replace("%", "")
    if not value or value in ("-", "—"):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def reconstruct_table(filename, category):

    path = os.path.join(SOURCE, filename)

    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))

    records = []
    i = 0

    while i < len(rows):

        row = [x.strip() for x in rows[i]]

        if len(row) < 7:
            i += 1
            continue

        # Find an entity's rupee-denominated row.
        if not row[0].isdigit() or "rupees" not in row[2].lower():
            i += 1
            continue

        rank = int(row[0])
        entity = row[1]

        rupee_values = row[3:7]
        usd_values = []
        share = None

        # The next row should contain the USD values.
        if i + 1 < len(rows):
            next_row = [x.strip() for x in rows[i + 1]]

            if len(next_row) >= 7 and "usd" in next_row[2].lower():
                usd_values = next_row[3:7]
                if len(next_row) > 7:
                    share = next_row[7]
                i += 1

        rupee_values = (rupee_values + [""] * 4)[:4]
        usd_values = (usd_values + [""] * 4)[:4]

        records.append({
            "rank": rank,
            "name": entity,
            "period_1_inr_crore": to_number(rupee_values[0]),
            "period_2_inr_crore": to_number(rupee_values[1]),
            "period_3_inr_crore": to_number(rupee_values[2]),
            "cumulative_inr_crore": to_number(rupee_values[3]),
            "period_1_usd_million": to_number(usd_values[0]),
            "period_2_usd_million": to_number(usd_values[1]),
            "period_3_usd_million": to_number(usd_values[2]),
            "cumulative_usd_million": to_number(usd_values[3]),
            "share_percent": to_number(share)
        })

        i += 1

    result = pd.DataFrame(records)

    output_path = os.path.join(
        OUTPUT, f"{category}_fdi_2000_2023.csv"
    )

    result.to_csv(output_path, index=False)

    print(f"\n{category.upper()} DATA")
    print(f"Records reconstructed: {len(result)}")
    print(f"Saved: {output_path}")

    if not result.empty:
        print(result.head(3).to_string(index=False))

    return result


def main():

    print("=" * 55)
    print("LEAKGUARD AI - FDI TABLE RECONSTRUCTION")
    print("=" * 55)

    results = {}

    for category, filename in TABLES.items():
        results[category] = reconstruct_table(filename, category)

    print("\nRECONSTRUCTION SUMMARY")

    for category, df in results.items():
        print(f"{category}: {len(df)} records")

    print("\nProcessing complete.")


if __name__ == "__main__":
    main()
