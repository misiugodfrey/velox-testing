# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Query IDs of the built-in benchmarks (``tpch`` and ``tpcds``).

A user's free-form selection (``--queries 23,14b``) is expanded into canonical catalog IDs (``Q23A``, ``Q23B``,
``Q14B``) by ``select_query_ids`` and nowhere else. Code below that boundary, such as result validation and CTAS
normalization, takes canonical IDs or file names and must not reinterpret a selection. The ``custom`` benchmark has
arbitrary IDs and its own parser.
"""

import re
from collections.abc import Iterable

# Built-in result filenames and CTAS tables use lower-case IDs; iteration
# tables (e.g. q23a_iteration_2) are not canonical results.
RESULT_QUERY_ID = re.compile(r"q([0-9]+)([ab]?)")
_QUERY_SELECTOR = re.compile(r"Q?([0-9]+)([AB]?)")


def result_id_sort_key(query_id: str) -> tuple[int, str]:
    match = RESULT_QUERY_ID.fullmatch(query_id)
    if match is None:
        raise ValueError(f"Invalid result query ID: {query_id!r}")
    number, suffix = match.groups()
    return int(number), suffix


def select_query_ids(available_ids: Iterable[str], selection: str | None) -> list[str]:
    """Select built-in statements by number or ID, in the requested order.

    A token with a suffix (``23a``, ``Q14B``) selects exactly that statement. A bare number selects the statement
    of that number or, for a template the catalog splits into parts (TPC-DS 14, 23, 24 and 39), every part of it in
    suffix order, so ``23`` selects ``Q23A`` and ``Q23B``. Each statement is selected at most once.
    """
    available = dict.fromkeys(available_ids)
    if not selection or not selection.strip():
        return list(available)

    selected: dict[str, None] = {}
    for token in selection.split(","):
        match = _QUERY_SELECTOR.fullmatch(token.strip().upper())
        if match:
            number, suffix = match.groups()
            query_id = f"Q{int(number)}{suffix}"
            if query_id in available:
                matched = [query_id]
            elif not suffix:
                matched = [part for part in (f"{query_id}A", f"{query_id}B") if part in available]
            else:
                matched = []
            if matched:
                selected.update(dict.fromkeys(matched))
                continue
        raise ValueError(f"Invalid Query ID: {token.strip()!r}. Select an ID from the benchmark catalog.")
    return list(selected)
