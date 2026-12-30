"""Unit tests for prefix-scoped 16-GPU guardrail in scripts/submit_yinhe_h200.py."""
from __future__ import annotations

from scripts.submit_yinhe_h200 import (
    DEFAULT_OWN_PREFIXES,
    compute_prefix_guardrail,
    parse_own_prefixes,
)


def test_prefix_guardrail_excludes_other_projects_and_enforces_16_cap():
    jobs = [
        {"job_id": "j1", "display_name": "fc-q38-v4-hybrid-2x4-z3-ossfix", "status": "Running", "gpus": 8, "resource_id": "quotam1od1nmgo75"},
        {"job_id": "j2", "display_name": "galbot-rua-dsv41-sft-v4-1x8", "status": "Running", "gpus": 8, "resource_id": "quotam1od1nmgo75"},
        {"job_id": "j3", "display_name": "galbot-rua-dsv41-hypa-s100", "status": "Running", "gpus": 4, "resource_id": "quotam1od1nmgo75"},
    ]
    prefixes = parse_own_prefixes(DEFAULT_OWN_PREFIXES)
    g8 = compute_prefix_guardrail(jobs, 8, own_prefixes=prefixes)
    assert g8["allowed"] is True
    assert g8["own_active_gpus"] == 8
    assert g8["projected_gpus"] == 16
    assert len(g8["active_jobs"]) == 1
    assert len(g8["other_account_jobs"]) == 2

    g9 = compute_prefix_guardrail(jobs, 9, own_prefixes=prefixes)
    assert g9["allowed"] is False
    assert g9["projected_gpus"] == 17


def test_prefix_guardrail_empty_prefixes_counts_all_account_jobs():
    jobs = [
        {"job_id": "j1", "display_name": "fc-train", "status": "Running", "gpus": 8, "resource_id": "quotam1od1nmgo75"},
        {"job_id": "j2", "display_name": "other-train", "status": "Running", "gpus": 8, "resource_id": "quotam1od1nmgo75"},
    ]
    g = compute_prefix_guardrail(jobs, 4, own_prefixes=parse_own_prefixes(""))
    assert g["allowed"] is False
    assert g["own_active_gpus"] == 16
    assert g["other_account_jobs"] == []
