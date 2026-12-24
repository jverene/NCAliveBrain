from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_all_mc_markdown_blocks_have_well_formed_tables_and_claim_scope():
    exp_path = ROOT / "docs" / "EXPERIMENTS.md"
    txt = exp_path.read_text(encoding="utf-8")
    blocks = re.findall(r"<!-- (MC_[A-Z0-9_]+)_BEGIN -->(.*?)<!-- \1_END -->", txt, flags=re.S)
    assert len(blocks) >= 3, f"expected at least MC_R1, MC_R2, MC_R4 blocks present, found {[b[0] for b in blocks]}"
    names = {b[0] for b in blocks}
    for required in ("MC_R1", "MC_R2", "MC_R4"):
        assert required in names

    for name, body in blocks:
        lines = body.splitlines()
        i = 0
        while i < len(lines):
            if not lines[i].lstrip().startswith("|"):
                i += 1
                continue
            table_lines = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            assert len(table_lines) >= 2, f"{name}: isolated pipe line {table_lines}"
            counts = {t.count("|") for t in table_lines}
            assert len(counts) == 1, f"{name}: ragged Markdown table (pipe counts {counts}) in rows:\n" + "\n".join(table_lines[:4])
            # Comparison/result tables carry Claim scope header (skip pure parameter/value listing tables if any without comparison, all ours should have it)
            header = table_lines[0]
            assert "Claim scope" in header, f"{name}: table header missing Claim scope column: {header}"
