import importlib
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCRIPT_MODULES = {
    "prepare": [
        "gsm8k",
        "ifeval",
        "arc_easy",
        "tulu3",
        "grpo_gsm8k",
    ],
    "train": [
        "sft",
        "grpo",
        "verify_sft_checkpoint",
    ],
    "eval": [
        "run",
        "infer_gsm8k",
        "infer_ifeval",
        "infer_arc_easy",
        "score_gsm8k",
        "score_ifeval",
        "score_arc_easy",
    ],
    "analysis": [
        "paired_gsm8k",
        "paired_ifeval",
        "paired_arc_easy",
        "paired_stats",
        "gsm8k_audit_decisions",
        "audit_gsm8k_rule4",
        "export_transition_cases",
    ],
    "utils": [
        "record_environment",
        "validate_experiments",
        "check_report_links",
    ],
}

EXPECTED_TASK_MODULES = {
    "gsm8k": ("infer_gsm8k", "score_gsm8k"),
    "ifeval": ("infer_ifeval", "score_ifeval"),
    "arc_easy": ("infer_arc_easy", "score_arc_easy"),
}


@pytest.fixture(autouse=True)
def add_project_root_to_sys_path(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT))


@pytest.mark.parametrize("package", ["scripts", *[f"scripts.{s}" for s in SCRIPT_MODULES]])
def test_script_packages_are_importable(package):
    assert importlib.import_module(package)


@pytest.mark.parametrize(
    ("stage", "module"),
    [
        (stage, module)
        for stage, modules in SCRIPT_MODULES.items()
        for module in modules
    ],
)
def test_script_module_files_exist(stage, module):
    assert (PROJECT_ROOT / "scripts" / stage / f"{module}.py").is_file()


def test_evaluation_task_modules_resolve_to_files():
    from scripts.eval.run import TASK_MODULES

    assert TASK_MODULES == EXPECTED_TASK_MODULES

    eval_dir = PROJECT_ROOT / "scripts" / "eval"
    for infer_module, score_module in TASK_MODULES.values():
        assert (eval_dir / f"{infer_module}.py").is_file()
        assert (eval_dir / f"{score_module}.py").is_file()


def test_tokenization_module_resolves_sft_template():
    from llm_post_training_lab.tokenization import TEMPLATE_PATH

    expected = (
        PROJECT_ROOT / "configs" / "templates" / "qwen3_sft_chat_template.jinja"
    )
    assert TEMPLATE_PATH == expected
    assert TEMPLATE_PATH.is_file()


def test_reports_directory_contains_only_markdown_reports():
    reports_dir = PROJECT_ROOT / "reports"
    assert list(reports_dir.rglob("*.md"))
    data_files = [
        path
        for pattern in ("*.json", "*.csv", "*.jsonl")
        for path in reports_dir.rglob(pattern)
    ]
    assert data_files == []
