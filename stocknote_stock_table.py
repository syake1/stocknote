"""A common chart selection path for tables containing listed stocks."""

import pandas as pd
import streamlit as st

from stocknote_candidate_view import candidate_code, selected_candidate


def stock_from_row(row):
    for column in ("コード", "code", "銘柄コード", "ticker", "銘柄"):
        value = row.get(column)
        if pd.isna(value) or not str(value).strip():
            continue
        value = str(value).strip()
        token, *description = value.split(maxsplit=1) if column == "銘柄" else [value]
        code = candidate_code(token.removesuffix(".0"))
        if code:
            name = next((str(row[col]).strip() for col in ("銘柄名", "name")
                         if pd.notna(row.get(col)) and str(row[col]).strip()), "")
            return {"code": code, "name": name or (description[0] if description else "")}
    return None


def select_stock_in_table(frame, *, key, height=None, column_config=None, style_func=None):
    table = pd.DataFrame(frame).reset_index(drop=True)
    stocks = [stock_from_row(row) for row in table.to_dict("records")]
    choices = {stock["code"]: stock for stock in stocks if stock}
    display = table.style.apply(style_func, axis=1) if style_func else table
    options = {"hide_index": True, "width": "stretch", "key": key}
    if height is not None:
        options["height"] = height
    if column_config:
        options["column_config"] = column_config
    if not choices:
        st.dataframe(display, **options)
        return None

    event = st.dataframe(display, on_select="rerun", selection_mode=("single-cell", "single-row"), **options)
    selection = event.selection
    coordinate = (tuple(map(tuple, selection.get("cells", ()))), tuple(selection.get("rows", ())))
    previous_key, picker_key = f"{key}_grid_selection", f"{key}_chart_stock"
    if coordinate != st.session_state.get(previous_key, ((), ())):
        stock = selected_candidate(stocks, selection)
        st.session_state[picker_key] = stock["code"] if stock else None
        st.session_state[previous_key] = coordinate
    if st.session_state.get(picker_key) not in choices and picker_key in st.session_state:
        st.session_state[picker_key] = None
    code = st.selectbox(
        "日足チャートを開く銘柄", list(choices), index=None, key=picker_key,
        format_func=lambda code: f"{code} {choices[code]['name']}".strip(),
    )
    return choices.get(code)


def render_stock_chart_table(frame, *, key, **kwargs):
    selected = select_stock_in_table(frame, key=key, **kwargs)
    if selected:
        from stocknote_candidate_chart import render_daily_chart

        render_daily_chart(selected, key=f"{key}_daily_chart")
