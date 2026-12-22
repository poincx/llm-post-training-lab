from pathlib import Path

from scripts.utils.check_report_links import check_report_links


def _make_repo(tmp_path: Path, report_text: str) -> tuple[Path, Path]:
    root = tmp_path / "repo"
    reports = root / "reports"
    reports.mkdir(parents=True)
    (reports / "report.md").write_text(report_text, encoding="utf-8")
    return root, reports


def test_tracked_relative_link_passes(tmp_path: Path):
    root, reports = _make_repo(tmp_path, "See [protocol](../docs/protocol.md).\n")
    docs = root / "docs"
    docs.mkdir()
    (docs / "protocol.md").write_text("# Protocol\n", encoding="utf-8")

    errors = check_report_links(
        root,
        reports_dir=reports,
        tracked_files={"docs/protocol.md", "reports/report.md"},
    )

    assert errors == []


def test_untracked_experiment_artifact_is_reported(tmp_path: Path):
    root, reports = _make_repo(
        tmp_path,
        "See [metadata](../experiments/runs/run_001/metadata.json).\n",
    )
    metadata = root / "experiments" / "runs" / "run_001" / "metadata.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text("{}\n", encoding="utf-8")

    errors = check_report_links(
        root,
        reports_dir=reports,
        tracked_files={"reports/report.md"},
    )

    assert len(errors) == 1
    assert "not tracked by Git" in errors[0]


def test_broken_link_is_reported(tmp_path: Path):
    root, reports = _make_repo(tmp_path, "See [missing](../docs/missing.md).\n")

    errors = check_report_links(
        root,
        reports_dir=reports,
        tracked_files={"reports/report.md"},
    )

    assert len(errors) == 1
    assert "broken link target" in errors[0]


def test_external_anchor_and_code_block_links_are_ignored(tmp_path: Path):
    root, reports = _make_repo(
        tmp_path,
        "[web](https://example.com/page)\n"
        "[anchor](#section)\n"
        "[mail](mailto:test@example.com)\n"
        "\n"
        "```md\n"
        "[inside code](../docs/not-real.md)\n"
        "```\n",
    )

    errors = check_report_links(
        root,
        reports_dir=reports,
        tracked_files={"reports/report.md"},
    )

    assert errors == []


def test_directory_link_requires_tracked_contents(tmp_path: Path):
    root, reports = _make_repo(tmp_path, "See [runs](../experiments/runs/).\n")
    runs_dir = root / "experiments" / "runs"
    runs_dir.mkdir(parents=True)
    (runs_dir / "run_001.json").write_text("{}\n", encoding="utf-8")

    errors = check_report_links(
        root,
        reports_dir=reports,
        tracked_files={"reports/report.md"},
    )
    assert len(errors) == 1
    assert "contains no Git-tracked files" in errors[0]

    errors = check_report_links(
        root,
        reports_dir=reports,
        tracked_files={"reports/report.md", "experiments/runs/run_001.json"},
    )
    assert errors == []
