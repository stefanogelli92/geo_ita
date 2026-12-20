import pandas as pd
import pytest
from geo_ita.data_enrichment import AddGeographicalInfo


def match(df):
    matcher = AddGeographicalInfo(df)
    matcher.set_comuni_tag("city")
    matcher.set_province_tag("province")
    matcher.run_simple_match()
    return matcher


@pytest.mark.parametrize("dtype", ["object", "category", "string"])
def test_scatter_duplicates_and_missing_context(dtype):
    df = pd.DataFrame({"city": ["Prato", None, "Milano", "Prato", "Prato", "Prato"],
                       "province": ["PO", "PO", None, "PO", "MI", None]},
                      index=[2, 2, 0, 7, 0, 2]).astype(dtype)
    df["payload"] = range(len(df))
    matcher = match(df)
    result = matcher.get_result(include_diagnostics=True)
    pd.testing.assert_frame_equal(result[df.columns], df)
    assert result.codice_comune.fillna(-1).tolist() == [100005, -1, 15146, 100005, -1, 100005]
    assert result.match_status.tolist() == ["matched", "missing", "matched", "matched", "unresolved", "matched"]
    assert matcher.get_result(drop_not_match=True).payload.tolist() == [0, 2, 3, 5]


def test_batch_overwrite_is_local():
    source = pd.DataFrame({"city":["Prato","Milano"],"province":["PO","MI"],"codice_comune":[0,1]})
    matcher = match(source)
    result = matcher.get_result(handle_duplicate_column="overwrite")
    assert result.codice_comune.tolist() == [100005, 15146]
    assert matcher.get_result(suffix="_new").codice_comune.tolist() == [0,1]
    assert source.codice_comune.tolist() == [0,1]


def test_empty_and_absent():
    for values in ([], [None, None]):
        src = pd.DataFrame({"city":values, "province":values},dtype=object)
        result = match(src).get_result(include_diagnostics=True)
        assert len(result) == len(values)
        assert result.match_status.eq("missing").all()
