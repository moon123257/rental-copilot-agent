from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.db import connect, init_db
from app.seed import seed_listings


@pytest.fixture
def settings(tmp_path):
    s = Settings(
        db_path=tmp_path / "test.db", trace_dir=tmp_path / "traces",
        planner_mode="rule", ai_base_url="https://example.invalid/v1",
        ai_api_key="", ai_model="test-model", max_steps=6,
    )
    init_db(s.db_path)
    with connect(s.db_path) as conn:
        seed_listings(conn)
    return s
