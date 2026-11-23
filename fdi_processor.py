
from pathlib import Path
import pdfplumber
import pandas as pd
import re

# ---------- Configuration ----------

BASE_DIR = Path(__file__).resolve().parent

PDF_FILES = {
    "1991_2005": BASE_DIR / "fdi_1991_2005.pdf",
    "2000_2023": BASE_DIR / "fdi_2000_2023.pdf"
}

OUTPUT_DIR = BASE_DIR / "fdi_processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------- Cleaning ----------

def clean_cell(value):
    """Clean extracted PDF cell text."""

    if value is None:
        return ""

    value = str(value)
    value = value.replace("\n", " ")
    value = re.sub(r"\s+", " ", value)

    return value.strip()


# ---------- PDF Processing ----------

def process_pdf(period, filename):

    print(f"\nProcessing: {filename.name}")

    if not filename.exists():
        print(f"ERROR: {filename.name} not found.")
        return 0

    extracted_text = []
    extracted_tables = []
    total_pages = 0

    with pdfplumber.open(filename) as pdf:

        total_pages = len(pdf.pages)
        print(f"Total pages: {total_pages}")

        for page_number, page in enumerate(pdf.pages, start=1):

            # Extract page text
            text = page.extract_text()

            if text:
                extracted_text.append(
                    f"\n\n===== PAGE {page_number} =====\n{text}"
                )

            # Extract tables
            tables = page.extract_tables()

            for table_number, table in enumerate(tables, start=1):

                if not table:
                    continue

                cleaned_table = [
                    [clean_cell(cell) for cell in row]
                    for row in table
                ]

                # Ignore completely empty rows
                cleaned_table = [
                    row for row in cleaned_table
                    if any(cell for cell in row)
                ]

                if not cleaned_table:
                    continue

                extracted_tables.append({
                    "page": page_number,
                    "table": table_number,
                    "rows": cleaned_table
                })

    # Save complete extracted text
    text_path = OUTPUT_DIR / f"fdi_{period}_extracted.txt"

    with open(text_path, "w", encoding="utf-8") as file:
        file.write("\n".join(extracted_text))

    # Save every detected table separately
    for item in extracted_tables:

        df = pd.DataFrame(item["rows"])

        output_path = OUTPUT_DIR / (
            f"fdi_{period}_page_{item['page']}"
            f"_table_{item['table']}.csv"
        )

        # Preserve every extracted row, including possible header rows
        df.to_csv(
            output_path,
            index=False,
            header=False,
            encoding="utf-8-sig"
        )

    table_count = len(extracted_tables)

    print(f"Pages processed: {total_pages}")
    print(f"Pages containing text: {len(extracted_text)}")
    print(f"Tables extracted: {table_count}")
    print(f"Text saved: {text_path}")

    return table_count


# ---------- Main ----------

def main():

    print("=" * 55)
    print("LEAKGUARD AI — FDI DATA PROCESSOR")
    print("=" * 55)

    total_tables = 0

    for period, filename in PDF_FILES.items():

        result = process_pdf(period, filename)
        total_tables += result

    print("\n" + "=" * 55)
    print("PDF PROCESSING COMPLETED")
    print(f"Total tables extracted: {total_tables}")
    print(f"Output folder: {OUTPUT_DIR}")
    print("=" * 55)


if __name__ == "__main__":
    main()
