import re
from io import BytesIO
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st


# =========================
# Utilities / Helpers
# =========================
def to_snake(s: str) -> str:
    s = re.sub(r"[^\w\s]", "", str(s))  # remove non-word chars
    s = re.sub(r"\s+", "_", s.strip())
    return s.lower()


def to_title(s: str) -> str:
    s = re.sub(r"[^\w\s]", " ", str(s))
    s = re.sub(r"\s+", " ", s.strip())
    return s.title()


def standardize_headers(df: pd.DataFrame, style: str = "snake") -> pd.DataFrame:
    if style == "snake":
        df.columns = [to_snake(c) for c in df.columns]
    elif style == "lower":
        df.columns = [str(c).strip().lower() for c in df.columns]
    elif style == "upper":
        df.columns = [str(c).strip().upper() for c in df.columns]
    elif style == "title":
        df.columns = [to_title(c) for c in df.columns]
    return df


def trim_strings(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)
    return df


def convert_dtypes_safe(df: pd.DataFrame) -> pd.DataFrame:
    try:
        return df.convert_dtypes()
    except Exception:
        return df


def remove_duplicates(df: pd.DataFrame, subset: Optional[List[str]], keep: str = "first") -> pd.DataFrame:
    return df.drop_duplicates(subset=subset if subset else None, keep=keep)


def fill_missing(
    df: pd.DataFrame,
    numeric_strategy: str = "none",
    categorical_strategy: str = "none",
    constant_value: Optional[str] = None,
) -> pd.DataFrame:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]

    # Numeric columns
    if numeric_strategy == "mean":
        df[num_cols] = df[num_cols].fillna(df[num_cols].mean(numeric_only=True))
    elif numeric_strategy == "median":
        df[num_cols] = df[num_cols].fillna(df[num_cols].median(numeric_only=True))
    elif numeric_strategy == "zero":
        df[num_cols] = df[num_cols].fillna(0)
    elif numeric_strategy == "ffill":
        df[num_cols] = df[num_cols].fillna(method="ffill")
    elif numeric_strategy == "bfill":
        df[num_cols] = df[num_cols].fillna(method="bfill")
    # else: none

    # Categorical columns
    if categorical_strategy == "mode":
        for c in cat_cols:
            if df[c].notna().any():
                df[c] = df[c].fillna(df[c].mode(dropna=True).iloc[0])
    elif categorical_strategy == "constant":
        df[cat_cols] = df[cat_cols].fillna(constant_value if constant_value is not None else "")
    elif categorical_strategy in ("ffill", "bfill"):
        df[cat_cols] = df[cat_cols].fillna(method=categorical_strategy)
    # else: none

    return df


def find_replace(
    df: pd.DataFrame,
    find: str,
    replace: str,
    columns: Optional[List[str]] = None,
    regex: bool = False,
) -> pd.DataFrame:
    cols = columns if columns else df.columns
    df[cols] = df[cols].replace(find, replace, regex=regex)
    return df


def split_column(
    df: pd.DataFrame,
    column: str,
    delimiter: str,
    new_col_prefix: Optional[str] = None,
    max_splits: Optional[int] = None,
) -> pd.DataFrame:
    if column not in df.columns:
        return df
    expand_df = df[column].astype(str).str.split(delimiter, n=max_splits, expand=True)
    prefix = new_col_prefix or column
    for i in range(expand_df.shape[1]):
        df[f"{prefix}_{i+1}"] = expand_df[i]
    return df


def merge_columns(df: pd.DataFrame, columns: List[str], new_col: str, sep: str = " ") -> pd.DataFrame:
    def _merge_row(row):
        vals = [str(x) for x in row if pd.notna(x)]
        return sep.join(vals)
    df[new_col] = df[columns].apply(_merge_row, axis=1)
    return df


def parse_dates(df: pd.DataFrame, columns: List[str], dayfirst: bool = False) -> pd.DataFrame:
    for c in columns:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce", dayfirst=dayfirst)
    return df


def add_computed_column(df: pd.DataFrame, new_col: str, expression: str) -> pd.DataFrame:
    # Limited eval using pandas, with only columns and numpy allowed
    local_dict = {col: df[col] for col in df.columns}
    local_dict["np"] = np
    try:
        df[new_col] = pd.eval(expression, local_dict=local_dict, engine="python")
    except Exception as e:
        st.warning(f"Could not compute column '{new_col}': {e}")
    return df


def filter_query(df: pd.DataFrame, query: str) -> pd.DataFrame:
    try:
        return df.query(query, engine="python")
    except Exception as e:
        st.warning(f"Invalid filter/query: {e}")
        return df


def sort_df(df: pd.DataFrame, by: List[str], ascending: bool = True) -> pd.DataFrame:
    if not by:
        return df
    try:
        return df.sort_values(by=by, ascending=ascending)
    except Exception as e:
        st.warning(f"Sort failed: {e}")
        return df


def pivot_table_df(
    df: pd.DataFrame,
    index: List[str],
    columns: Optional[List[str]],
    values: str,
    aggfunc: str = "sum",
    fill_value=0,
    margins=True,
) -> pd.DataFrame:
    agg = aggfunc if aggfunc in ["sum", "mean", "count", "max", "min"] else "sum"
    pv = pd.pivot_table(
        df,
        index=index,
        columns=columns if columns else None,
        values=values,
        aggfunc=agg,
        fill_value=fill_value,
        margins=margins,
    )
    # Flatten columns if MultiIndex
    if isinstance(pv.columns, pd.MultiIndex):
        pv.columns = ["_".join([str(x) for x in tup if str(x) != ""]) for tup in pv.columns.values]
    pv = pv.reset_index()
    return pv


def auto_adjust_column_width(worksheet, df: pd.DataFrame):
    for idx, col in enumerate(df.columns):
        # Header width
        max_len = len(str(col)) + 2
        # Data width
        if not df.empty:
            series = df[col].astype(str)
            max_len = max(max_len, series.map(len).max() + 2)
        worksheet.set_column(idx, idx, min(max_len, 60))  # cap width




_pattern = re.compile(r'[```math```\*\?:/\```')

def safe_sheet_name(name: str) -> str:
    s = _pattern.sub("_", str(name or ""))
    s = s.strip("'").strip()
    s = s[:31]
    return s or "Sheet"


def write_df_sheet(writer, df: pd.DataFrame, sheet_name: str):
    df.to_excel(writer, sheet_name=sheet_name, index=False)
    ws = writer.sheets[sheet_name]
    auto_adjust_column_width(ws, df)


def apply_conditional_formats(
    workbook,
    worksheet,
    df: pd.DataFrame,
    highlight_blanks: bool = False,
    duplicate_col: Optional[str] = None,
):
    nrows, ncols = df.shape
    # Data region is rows 1..nrows, cols 0..ncols-1 (since header at row 0)
    if highlight_blanks and nrows > 0 and ncols > 0:
        fmt_blank = workbook.add_format({"bg_color": "#FFE5E5"})
        worksheet.conditional_format(1, 0, nrows, ncols - 1, {"type": "blanks", "format": fmt_blank})

    if duplicate_col and duplicate_col in df.columns and nrows > 0:
        col_idx = df.columns.get_loc(duplicate_col)
        fmt_dup = workbook.add_format({"bg_color": "#FFF2CC"})
        worksheet.conditional_format(1, col_idx, nrows, col_idx, {"type": "duplicate", "format": fmt_dup})


def add_data_validation_list(worksheet, df: pd.DataFrame, column: str, options: List[str]):
    if column not in df.columns or not options:
        return
    nrows, _ = df.shape
    col_idx = df.columns.get_loc(column)
    worksheet.data_validation(1, col_idx, nrows, col_idx, {
        "validate": "list",
        "source": options,
        "ignore_blank": True,
        "error_title": "Invalid choice",
        "error_message": "Please select a value from the list."
    })


def insert_pivot_chart(workbook, worksheet, pivot_df: pd.DataFrame, start_cell="B2", chart_type="column"):
    # Assumes pivot_df written with index=False
    nrows, ncols = pivot_df.shape
    if nrows == 0 or ncols <= 1:
        return

    chart = workbook.add_chart({"type": chart_type})
    # Categories are first column (row 1..nrows)
    # Use zero-based indices: (first_row, first_col, last_row, last_col)
    # Header row is 0; data starts at row 1
    for series_col in range(1, ncols):
        chart.add_series({
            "name":       [worksheet.get_name(), 0, series_col],
            "categories": [worksheet.get_name(), 1, 0, nrows, 0],
            "values":     [worksheet.get_name(), 1, series_col, nrows, series_col],
        })
    chart.set_title({"name": "Pivot Chart"})
    chart.set_x_axis({"name": str(pivot_df.columns[0])})
    chart.set_y_axis({"name": "Values"})
    chart.set_legend({"position": "bottom"})
    worksheet.insert_chart(start_cell, chart)


# =========================
# Streamlit App
# =========================
st.set_page_config(page_title="Excel Automation App", layout="wide")
st.title("Excel Automation App")
st.caption("Automate common Excel tasks: clean, transform, pivot, chart, format, validate, combine, and export.")

uploaded = st.file_uploader("Upload an Excel file (.xlsx)", type=["xlsx"])
if not uploaded:
    st.info("Upload an .xlsx file to get started.")
    st.stop()

# Read all sheets
try:
    sheets_dict: Dict[str, pd.DataFrame] = pd.read_excel(uploaded, sheet_name=None, engine="openpyxl")
except Exception as e:
    st.error(f"Could not read Excel file: {e}")
    st.stop()

sheet_names = list(sheets_dict.keys())
selected_sheet = st.selectbox("Select a sheet to process", sheet_names)
df = sheets_dict[selected_sheet].copy()

with st.expander("Preview (top 10 rows)", expanded=False):
    st.dataframe(df.head(10), use_container_width=True)

st.markdown("---")
left, right = st.columns([1.2, 1])

with left:
    st.subheader("Transformations")

    # 1) Cleaning
    st.markdown("• Cleaning")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        use_headers = st.checkbox("Standardize headers", value=True)
        header_style = st.selectbox("Header style", ["snake", "lower", "upper", "title"])
    with c2:
        use_trim = st.checkbox("Trim text", value=True)
    with c3:
        use_convert = st.checkbox("Auto dtypes", value=True)
    with c4:
        use_dedup = st.checkbox("Remove duplicates", value=False)
    dedup_cols = st.multiselect("Duplicate subset columns (blank = all cols)", df.columns.tolist()) if use_dedup else []
    dedup_keep = st.selectbox("Dedup keep", ["first", "last", "False"], index=0) if use_dedup else "first"
    if dedup_keep == "False":
        dedup_keep = False

    st.markdown("• Missing values")
    c5, c6, c7 = st.columns(3)
    with c5:
        num_strategy = st.selectbox("Numeric strategy", ["none", "mean", "median", "zero", "ffill", "bfill"], index=0)
    with c6:
        cat_strategy = st.selectbox("Categorical strategy", ["none", "mode", "constant", "ffill", "bfill"], index=0)
    with c7:
        const_val = st.text_input("Constant value (if chosen)", value="")

    # 2) Transform
    st.markdown("• Transform")
    use_find_replace = st.checkbox("Find & Replace", value=False)
    if use_find_replace:
        c8, c9, c10 = st.columns([1, 1, 1])
        with c8:
            find_text = st.text_input("Find")
        with c9:
            replace_text = st.text_input("Replace with")
        with c10:
            use_regex = st.checkbox("Regex", value=False)
        fr_cols = st.multiselect("Columns to replace (blank = all)", df.columns.tolist())

    use_split = st.checkbox("Split column", value=False)
    if use_split:
        split_col = st.selectbox("Column to split", df.columns.tolist())
        split_delim = st.text_input("Delimiter", value=",")
        split_prefix = st.text_input("New column prefix (optional)", value="")

    use_merge = st.checkbox("Merge columns", value=False)
    if use_merge:
        merge_cols = st.multiselect("Columns to merge", df.columns.tolist())
        merge_new = st.text_input("New column name", value="merged")
        merge_sep = st.text_input("Separator", value=" ")

    use_parse_dates = st.checkbox("Parse dates", value=False)
    if use_parse_dates:
        date_cols = st.multiselect("Date columns", df.columns.tolist())
        dayfirst = st.checkbox("Day first (DD/MM...)", value=False)

    use_computed = st.checkbox("Computed column", value=False)
    if use_computed:
        new_col_name = st.text_input("New column name", value="calc")
        expression = st.text_input("Expression (e.g., price * qty or np.where(qty>0, price, 0))", value="")

    use_filter = st.checkbox("Filter/query rows", value=False)
    if use_filter:
        query_expr = st.text_input("pandas query (use backticks for spaces)", value="")

    use_sort = st.checkbox("Sort", value=False)
    if use_sort:
        sort_cols = st.multiselect("Sort by", df.columns.tolist())
        sort_asc = st.checkbox("Ascending", value=True)

    # 3) Pivot & Chart
    st.markdown("• Pivot & Chart")
    use_pivot = st.checkbox("Build pivot table", value=False)
    pv_index = pv_cols = pv_value = pv_agg = None
    pv_chart = False
    pv_chart_type = "column"
    if use_pivot:
        pv_index = st.multiselect("Pivot index", df.columns.tolist())
        pv_cols = st.multiselect("Pivot columns (optional)", df.columns.tolist())
        pv_value = st.selectbox("Pivot values", df.columns.tolist())
        pv_agg = st.selectbox("Aggregation", ["sum", "mean", "count", "max", "min"], index=0)
        pv_chart = st.checkbox("Add chart from pivot", value=True)
        pv_chart_type = st.selectbox("Chart type", ["column", "line", "bar", "area"], index=0)

with right:
    st.subheader("Excel Output Formatting")

    hl_blanks = st.checkbox("Highlight blanks", value=False)
    dup_col = st.selectbox("Highlight duplicates in column", ["(none)"] + df.columns.tolist())
    dup_col = None if dup_col == "(none)" else dup_col

    dv_enable = st.checkbox("Data validation list (dropdown)", value=False)
    dv_col = st.selectbox("Validation column", df.columns.tolist()) if dv_enable else None
    dv_values_raw = st.text_input("Validation choices (comma-separated)", value="") if dv_enable else ""

    st.subheader("Combine / Split sheets")
    combine_all = st.checkbox("Combine all sheets into one", value=False)
    split_enable = st.checkbox("Split current sheet into multiple sheets by a column", value=False)
    split_colname = st.selectbox("Split by column", df.columns.tolist()) if split_enable else None

st.markdown("---")
run = st.button("Run automation")

if run:
    work_df = df.copy()

    # Cleaning
    if use_headers:
        work_df = standardize_headers(work_df, header_style)
    if use_trim:
        work_df = trim_strings(work_df)
    if use_convert:
        work_df = convert_dtypes_safe(work_df)
    if use_dedup:
        work_df = remove_duplicates(work_df, dedup_cols, keep=dedup_keep)

    # Missing values
    work_df = fill_missing(work_df, num_strategy, cat_strategy, const_val if const_val != "" else None)

    # Transform
    if use_find_replace and find_text != "":
        work_df = find_replace(work_df, find_text, replace_text, fr_cols if fr_cols else None, regex=use_regex)
    if use_split:
        work_df = split_column(work_df, split_col, split_delim, split_prefix or None)
    if use_merge and merge_cols and merge_new:
        work_df = merge_columns(work_df, merge_cols, merge_new, merge_sep)
    if use_parse_dates and date_cols:
        work_df = parse_dates(work_df, date_cols, dayfirst=dayfirst)
    if use_computed and new_col_name and expression:
        work_df = add_computed_column(work_df, new_col_name, expression)
    if use_filter and query_expr:
        work_df = filter_query(work_df, query_expr)
    if use_sort and sort_cols:
        work_df = sort_df(work_df, sort_cols, ascending=sort_asc)

    # Pivot
    pivot_df = None
    if use_pivot and pv_value and pv_index:
        try:
            pivot_df = pivot_table_df(work_df, pv_index, pv_cols if pv_cols else None, pv_value, pv_agg)
        except Exception as e:
            st.warning(f"Pivot failed: {e}")
            pivot_df = None

    # Combine/split
    combined_df = None
    split_dfs: Dict[str, pd.DataFrame] = {}
    if combine_all and len(sheets_dict) > 1:
        tmp = []
        for nm, sdf in sheets_dict.items():
            sdf2 = sdf.copy()
            sdf2["source_sheet"] = nm
            tmp.append(sdf2)
        combined_df = pd.concat(tmp, ignore_index=True)

    if split_enable and split_colname and split_colname in work_df.columns:
        for key, sdf in work_df.groupby(split_colname):
            sheet_nm = safe_sheet_name(f"{split_colname}_{key}")
            split_dfs[sheet_nm] = sdf.copy()

    # Write output
    output = BytesIO()
    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        # Cleaned/Transformed data
        main_sheet = "CleanedData"
        write_df_sheet(writer, work_df, main_sheet)

        # Apply Excel-level features
        workbook = writer.book
        ws_main = writer.sheets[main_sheet]
        apply_conditional_formats(workbook, ws_main, work_df, highlight_blanks=hl_blanks, duplicate_col=dup_col)

        if dv_enable and dv_col and dv_values_raw:
            choices = [c.strip() for c in dv_values_raw.split(",") if c.strip() != ""]
            if choices:
                add_data_validation_list(ws_main, work_df, dv_col, choices)

        # Pivot (and optional chart)
        if pivot_df is not None:
            pv_sheet = "Pivot"
            write_df_sheet(writer, pivot_df, pv_sheet)
            if pv_chart:
                ws_pv = writer.sheets[pv_sheet]
                insert_pivot_chart(workbook, ws_pv, pivot_df, start_cell="B2", chart_type=pv_chart_type)

        # Combined sheet
        if combined_df is not None:
            write_df_sheet(writer, combined_df, "AllData")

        # Split sheets
        for nm, sdf in split_dfs.items():
            write_df_sheet(writer, sdf, nm)

    output.seek(0)
    st.success("Automation complete! Download your file below.")
    st.download_button(
        "Download processed Excel",
        data=output.getvalue(),
        file_name="automated_excel.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    with st.expander("Result preview (top 10 rows)", expanded=False):
        st.dataframe(work_df.head(10), use_container_width=True)