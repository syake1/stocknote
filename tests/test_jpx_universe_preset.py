import ast
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from streamlit.testing.v1 import AppTest

import stocknote_tracking
import stocknote_universe


SCANNER = Path(__file__).resolve().parents[1] / "pages" / "1_統合スキャナー.py"


class State(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def test_jpx_preset_matches_the_supplied_replacement_file():
    full = stocknote_universe.load_jpx_universe()
    assert full["コード"].nunique() == len(full) == 3689
    assert {"8331", "9007", "285A"} <= set(full["コード"])
    assert stocknote_universe.matches_jpx_universe(full.iloc[::-1])
    assert not stocknote_universe.matches_jpx_universe(full.iloc[:786])


def test_uploaded_jpx_preset_sets_the_link_without_overwriting_saved_csv():
    full = stocknote_universe.load_jpx_universe()
    state = State(upload=[object()], use_jpx_universe=False, scan_results=[{}])
    st = SimpleNamespace(session_state=state, query_params={})

    def unexpected(*args, **kwargs):
        raise AssertionError("The bundled choice must not overwrite saved CSV")

    namespace = {"st": st, "merge_uploaded": lambda files: full,
                 "matches_jpx_universe": stocknote_universe.matches_jpx_universe,
                 "save_saved_universe": unexpected}
    script = ast.parse(SCANNER.read_text(encoding="utf-8-sig"))
    functions = [node for node in script.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"sync_universe_link", "register_uploaded_universe"}]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SCANNER), "exec"), namespace)
    namespace["register_uploaded_universe"]("upload")
    assert state.use_jpx_universe
    assert st.query_params == {"universe": "jpx"}
    assert state.scan_results is None
    assert state.universe_upload_message[0] == "success"


def test_saved_link_restores_full_analysis_scope_in_a_new_session(monkeypatch):
    short = pd.DataFrame({"コード": ["9007"], "銘柄名": ["小田急電鉄"]})
    monkeypatch.setattr(stocknote_universe, "load_universe", lambda: (short, {}))
    monkeypatch.setattr(stocknote_tracking, "load_active", lambda: [])
    app = AppTest.from_file(str(SCANNER), default_timeout=25)
    app.query_params["universe"] = "jpx"
    app.run()
    assert not app.exception
    assert app.toggle(key="use_jpx_universe").value is True
    assert len(app.selectbox(key="scanner_fundamental_code").options) == 3689
    assert any("東証全33業種 3,689銘柄" in item.value for item in app.success)
    app.toggle(key="use_jpx_universe").set_value(False).run()
    assert not app.exception
    assert "universe" not in app.query_params
    assert app.selectbox(key="scanner_fundamental_code").options == ["9007 小田急電鉄"]
    assert app.session_state.scan_results is None
