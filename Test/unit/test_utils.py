import pytest
import pandas as pd
from geo_ita.src import config as cfg
from geo_ita.src.utils import (
    CodeLevel, GeoLevel, infer_geographical_category, get_tag_registry,
    ensure_list, clean_htmltext, test_column_in_dataframe as check_column,
)

@pytest.mark.parametrize("values,expected", [
    ([1001, "1002", 1003], CodeLevel.CODE),
    (["FI", "MI", "RM"], CodeLevel.SIGLA),
    (["Firenze", "Milano", "Roma"], CodeLevel.DENOMINATION),
    ([None, float("nan")], CodeLevel.DENOMINATION),
    ([], CodeLevel.DENOMINATION),
])
def test_category(values, expected):
    assert infer_geographical_category(values) == expected

@pytest.mark.parametrize("code,level,expected", [
    (CodeLevel.CODE, GeoLevel.COMUNE, cfg.TAG_CODICE_COMUNE),
    (CodeLevel.SIGLA, GeoLevel.PROVINCIA, cfg.TAG_SIGLA),
    (CodeLevel.DENOMINATION, GeoLevel.REGIONE, cfg.TAG_REGIONE),
])
def test_registry_mapping(code, level, expected):
    assert get_tag_registry(code, level) == expected

def test_unsupported_registry_mapping():
    with pytest.raises(Exception, match="Invalid code"):
        get_tag_registry(CodeLevel.SIGLA, GeoLevel.COMUNE)

def test_ensure_list():
    assert ensure_list("Roma") == ["Roma"]
    assert ensure_list(["Roma"]) == ["Roma"]
    assert ensure_list(None, []) == []

def test_clean_htmltext():
    assert clean_htmltext("  ROMA,   Italia! ") == "roma italia"

def test_check_column():
    df = pd.DataFrame({"city": ["Roma"]})
    check_column(df, "city")
    with pytest.raises(Exception, match="not found"):
        check_column(df, "missing")


@pytest.mark.parametrize("name, expected", [
    ("Forlì", "forli"), ("Forli\u0300", "forli"), ("Straße", "strasse"),
    ("Cœur", "coeur"), ("Bressanone/Brixen", "bressanone brixen"),
])
def test_local_name_folding(name, expected):
    from geo_ita.src.utils import clean_denomination_text_value
    assert clean_denomination_text_value(name) == expected
