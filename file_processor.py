"""LeakGuard AI universal file processor: PDF, XLSX, CSV, DOCX and JSON."""
from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from analysis_engine import render_analysis


SUPPORTED_TYPES = ["pdf", "xlsx", "xlsm", "xls", "csv", "docx", "json"]


def _columns(columns):
    out, counts = [], {}

    for i, value in enumerate(columns):
        name = str(value).strip() if value is not None else ""

        if not name or name.lower() in {"nan", "none", "unnamed"}:
            name = f"column_{i + 1}"

        name = re.sub(r"\s+", " ", name)
        counts[name] = counts.get(name, 0) + 1

        if counts[name] > 1:
            name = f"{name}_{counts[name]}"

        out.append(name)

    return out


def _clean(df):
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()
    df.columns = _columns(df.columns)
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")

    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].map(
                lambda x: x.strip() if isinstance(x, str) else x
            )

            vals = df[col].dropna().astype(str).str.replace(
                ",", "", regex=False
            )

            if len(vals):
                nums = pd.to_numeric(vals, errors="coerce")

                if nums.notna().mean() >= 0.85:
                    df[col] = pd.to_numeric(
                        df[col].astype(str).str.replace(
                            ",", "", regex=False
                        ),
                        errors="coerce"
                    )

    return df.reset_index(drop=True)


def _json_tables(data: Any):
    found = []

    def walk(value, path="root"):
        if isinstance(value, list):
            if value and all(isinstance(x, dict) for x in value):
                found.append((path, pd.json_normalize(value)))
            elif value and all(
                not isinstance(x, (dict, list)) for x in value
            ):
                found.append((path, pd.DataFrame({"value": value})))
            else:
                for i, item in enumerate(value):
                    walk(item, f"{path}_{i + 1}")

        elif isinstance(value, dict):
            if value and all(
                not isinstance(v, (dict, list)) for v in value.values()
            ):
                found.append((path, pd.json_normalize([value])))
            else:
                for key, item in value.items():
                    walk(item, f"{path}_{key}")

    walk(data)
    return [(name, _clean(frame)) for name, frame in found if not frame.empty]


def extract_uploaded_file(uploaded_file):
    """Extract a Streamlit UploadedFile into filename, text, tables and messages."""

    filename = uploaded_file.name
    suffix = Path(filename).suffix.lower().lstrip(".")
    raw = uploaded_file.getvalue()

    result = {
        "filename": filename,
        "file_type": suffix,
        "text": "",
        "tables": [],
        "messages": []
    }

    if suffix == "csv":
        error = None

        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                frame = pd.read_csv(
                    io.BytesIO(raw),
                    encoding=encoding,
                    sep=None,
                    engine="python"
                )
                result["tables"].append({
                    "name": "CSV data",
                    "data": _clean(frame)
                })
                break
            except Exception as exc:
                error = exc
        else:
            raise ValueError(f"Could not read CSV: {error}")

    elif suffix in {"xlsx", "xlsm", "xls"}:
        engine = "xlrd" if suffix == "xls" else "openpyxl"
        book = pd.ExcelFile(io.BytesIO(raw), engine=engine)
        result["messages"].append(
            f"Workbook sheets: {', '.join(book.sheet_names)}"
        )

        for sheet in book.sheet_names:
            # Detect headers below report titles or metadata preambles.
            raw_sheet = pd.read_excel(book, sheet_name=sheet, header=None, dtype=object)
            if raw_sheet.empty:
                continue
            scan = raw_sheet.head(min(30, len(raw_sheet)))
            counts = scan.notna().sum(axis=1)
            nonempty_rows = counts[counts > 0]
            if nonempty_rows.empty:
                continue
            max_count = int(nonempty_rows.max())
            header_idx = int(nonempty_rows[nonempty_rows == max_count].index[0])
            frame = raw_sheet.iloc[header_idx + 1:].copy()
            frame.columns = _columns(raw_sheet.iloc[header_idx].tolist())
            frame = _clean(frame)
            if not frame.empty:
                result["tables"].append({"name": sheet, "data": frame})

    elif suffix == "pdf":
        try:
            import pdfplumber
        except ImportError as exc:
            raise RuntimeError(
                "Install PDF support: pip install pdfplumber"
            ) from exc

        pages = []

        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            result["messages"].append(f"PDF pages: {len(pdf.pages)}")

            for page_number, page in enumerate(pdf.pages, 1):
                text = page.extract_text() or ""

                if text.strip():
                    pages.append(
                        f"--- Page {page_number} ---\n{text}"
                    )

                tables = page.extract_tables() or []

                for table_number, table in enumerate(tables, 1):
                    if not table or len(table) < 2:
                        continue

                    frame = _clean(
                        pd.DataFrame(
                            table[1:],
                            columns=_columns(table[0])
                        )
                    )

                    if not frame.empty:
                        result["tables"].append({
                            "name": (
                                f"Page {page_number} — "
                                f"Table {table_number}"
                            ),
                            "data": frame
                        })

        result["text"] = "\n\n".join(pages)

        if not result["tables"]:
            result["messages"].append(
                "No selectable tables found. Scanned PDFs require OCR; "
                "OCR is not enabled in this version."
            )

    elif suffix == "docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError(
                "Install Word support: pip install python-docx"
            ) from exc

        doc = Document(io.BytesIO(raw))
        paragraphs = [
            paragraph.text.strip()
            for paragraph in doc.paragraphs
            if paragraph.text.strip()
        ]

        result["text"] = "\n".join(paragraphs)

        for table_number, table in enumerate(doc.tables, 1):
            rows = [
                [cell.text.strip() for cell in row.cells]
                for row in table.rows
            ]

            if len(rows) >= 2:
                frame = _clean(
                    pd.DataFrame(
                        rows[1:],
                        columns=_columns(rows[0])
                    )
                )

                if not frame.empty:
                    result["tables"].append({
                        "name": f"Word table {table_number}",
                        "data": frame
                    })

        result["messages"].append(
            f"Paragraphs: {len(paragraphs)}; "
            f"tables: {len(result['tables'])}"
        )

    elif suffix == "json":
        payload = json.loads(raw.decode("utf-8-sig"))

        result["tables"] = [
            {"name": name, "data": frame}
            for name, frame in _json_tables(payload)
        ]

        result["text"] = json.dumps(
            payload,
            ensure_ascii=False,
            indent=2
        )[:20000]

        result["messages"].append(
            f"JSON tabular structures found: {len(result['tables'])}"
        )

    else:
        raise ValueError(f"Unsupported format: .{suffix}")

    if not result["tables"] and not result["text"]:
        result["messages"].append(
            "No extractable text or table data was found."
        )

    return result


def _date_cols(df):
    found = []

    for col in df.columns:
        name = str(col).lower()

        if any(
            keyword in name
            for keyword in ("date", "year", "month", "time", "period")
        ):
            found.append(col)

        elif df[col].dtype == "object":
            parsed = pd.to_datetime(
                df[col],
                errors="coerce",
                dayfirst=True
            )

            if parsed.notna().mean() >= 0.7 and parsed.notna().sum() >= 2:
                found.append(col)

    return found


def _numeric_cols(df):
    found = []

    for col in df.columns:
        values = pd.to_numeric(
            df[col].astype(str)
            .str.replace(",", "", regex=False)
            .str.replace("₹", "", regex=False),
            errors="coerce"
        )

        if values.notna().sum() >= 2 and values.notna().mean() >= 0.5:
            found.append(col)

    return found


def _render_table(df, key):
    st.dataframe(df.head(100), use_container_width=True)

    numeric_columns = _numeric_cols(df)

    if not numeric_columns:
        st.info(
            "No numeric metric with enough usable values "
            "was detected for charting."
        )
        return

    date_columns = _date_cols(df)
    left, right = st.columns(2)

    with left:
        x = st.selectbox(
            "Horizontal axis",
            date_columns if date_columns else list(df.columns),
            key=f"{key}_x"
        )

    with right:
        y = st.selectbox(
            "Metric",
            numeric_columns,
            key=f"{key}_y"
        )

    chart = df[[x, y]].copy()
    chart[y] = pd.to_numeric(
        chart[y].astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("₹", "", regex=False),
        errors="coerce"
    )
    chart = chart.dropna(subset=[y])

    if chart.empty:
        st.warning("No valid numeric values to chart.")
        return

    parsed = pd.to_datetime(
        chart[x],
        errors="coerce",
        dayfirst=True
    )

    if parsed.notna().mean() >= 0.7:
        chart = (
            chart.assign(_date=parsed)
            .dropna(subset=["_date"])
            .sort_values("_date")
        )

        fig = px.line(
            chart,
            x="_date",
            y=y,
            markers=True,
            title=f"{y} over time"
        )

    else:
        chart[x] = chart[x].astype(str)
        chart = chart.head(30)

        fig = px.bar(
            chart,
            x=x,
            y=y,
            title=f"{y} by {x}"
        )

        st.caption(
            "No clear date field detected: this is a category "
            "comparison, not a time trend."
        )

    st.plotly_chart(fig, use_container_width=True)


def render_file_processor():
    st.header("Universal Data Intelligence")
    st.caption(
        "Upload files independently. LeakGuard extracts text and tables, "
        "previews the data and analyses structured data it can identify."
    )

    uploads = st.file_uploader(
        "Upload files",
        type=SUPPORTED_TYPES,
        accept_multiple_files=True,
        key="leakguard_universal_upload"
    )

    if not uploads:
        st.info(
            "Start by uploading a PDF, Excel workbook, CSV, "
            "Word document or JSON file."
        )
        return

    for i, uploaded in enumerate(uploads):
        st.divider()
        st.subheader(uploaded.name)

        try:
            result = extract_uploaded_file(uploaded)
        except Exception as exc:
            st.error(f"Could not process this file: {exc}")
            continue

        st.success(
            f"Recognised format: {result['file_type'].upper()}"
        )

        for message in result["messages"]:
            st.caption(message)

        if result["text"]:
            with st.expander("Extracted text preview"):
                st.text(result["text"][:12000])

        if not result["tables"]:
            st.warning(
                "No tabular data extracted. Text may still have "
                "been extracted successfully."
            )
            continue

        st.write(
            f"Extracted **{len(result['tables'])}** table(s)."
        )

        # Preview and download each extracted table.
        for j, table in enumerate(result["tables"]):
            with st.expander(
                f"{table['name']} · {len(table['data'])} rows × "
                f"{len(table['data'].columns)} columns",
                expanded=(j == 0)
            ):
                _render_table(
                    table["data"],
                    f"upload_{i}_{j}"
                )

                safe_name = re.sub(
                    r"[^A-Za-z0-9_-]+",
                    "_",
                    Path(uploaded.name).stem
                )

                st.download_button(
                    "Download extracted table as CSV",
                    table["data"].to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"{safe_name}_table_{j + 1}.csv",
                    mime="text/csv",
                    key=f"download_{i}_{j}"
                )

        # Analyse all structured tables from this uploaded file.
        st.divider()
        render_analysis(result["tables"])