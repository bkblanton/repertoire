import json

import pytest
from helpers import run_fixture

from repertoire import budget
from repertoire.character import analyze as character
from repertoire.engine import analyze as engine
from repertoire.hce import analyze as hce
from repertoire.openings import analyze as openings
from repertoire.preparation import analyze as preparation
from repertoire.ratings import analyze as ratings
from repertoire.report_insights import analyze as report_insights
from repertoire.vulnerabilities import analyze as vulnerabilities


@pytest.fixture(autouse=True)
def evaluation_store(tmp_path, monkeypatch):
    """Every test gets its own empty evaluation store, export, index, and HCE store, never the local ones."""
    path = tmp_path / 'evals.sqlite'
    monkeypatch.setattr('repertoire.evals.STORE', path)
    monkeypatch.setattr('repertoire.evals.EXPORT', tmp_path / 'lichess_db_eval.jsonl.zst')
    monkeypatch.setattr('repertoire.evals.INDEX', tmp_path / 'lichess_db_eval.idx')
    monkeypatch.setattr('repertoire.hce.STORE', tmp_path / 'hce.sqlite')
    monkeypatch.setattr('repertoire.hce.STOCKFISH_DIR', tmp_path / 'stockfish')
    monkeypatch.delenv('STOCKFISH16_PATH', raising=False)
    return path


@pytest.fixture
def complete(tmp_path, monkeypatch):
    report, cache = run_fixture(tmp_path, monkeypatch, common_entry=True)
    path = tmp_path / 'white.json'
    for name, analyze in [
        ('vulnerabilities', vulnerabilities),
        ('preparation', preparation),
        ('character', character),
        ('ratings', ratings),
        ('openings', openings),
        ('insights', report_insights),
        ('engine', engine),
        ('hce', hce),
    ]:
        data = analyze(path, cache)
        path.with_suffix(f'.{name}.json').write_text(json.dumps(data))
    budget.run(path, cache)
    return path, report
