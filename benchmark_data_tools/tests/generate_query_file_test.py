# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
import subprocess
import sys
from pathlib import Path

import pytest
from generate_query_file import generate_queries_json

SCRIPT = Path(__file__).resolve().parent.parent / "generate_query_file.py"


def test_tpcds_queries_are_not_generated_from_duckdb(tmp_path: Path):
    queries_dir = tmp_path / "queries"

    with pytest.raises(ValueError, match=re.escape("common/testing/queries/tpcds/queries.json")):
        generate_queries_json("tpcds", queries_dir)

    assert not queries_dir.exists()


def test_command_line_refuses_tpcds_with_a_pointer_to_the_catalog(tmp_path: Path):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--benchmark-type", "tpcds", "--queries-dir-path", str(tmp_path / "queries")],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "common/testing/queries/tpcds/queries.json" in result.stderr
    assert not (tmp_path / "queries").exists()
