import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "geo_ita"

def test_all_python_sources_compile():
    for path in SRC.rglob("*.py"):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")

def test_google_integration_removed():
    for path in (SRC / "src/config.py", SRC / "src/_data_enrichment.py"):
        text = path.read_text(encoding="utf-8")
        for marker in ("google_search_api_key", "google_search_cse_id",
                       "googleapiclient", "googlesearch", "def google_query"):
            assert marker not in text
    for name in ("requirements.txt", "setup.py"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "google-api-python-client" not in text
        assert "googlesearch-python" not in text

def test_tls_verification_not_disabled():
    tree = ast.parse((SRC / "src/_data_enrichment.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg in {"verify", "verify_ssl"}:
            assert not (isinstance(node.value, ast.Constant) and node.value.value is False)
        if isinstance(node, ast.Attribute):
            assert not (isinstance(node.value, ast.Name) and node.value.id == "ssl"
                        and node.attr == "CERT_NONE")
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Attribute) and target.attr == "check_hostname":
                    assert not (isinstance(node.value, ast.Constant) and node.value.value is False)
