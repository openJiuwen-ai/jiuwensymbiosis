# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Trace Feedback Loop offline analysis (P2/P3).

See ``design/trace-feedback-loop.md``. Loads trace JSON written
by ``TraceRail``, clusters failed steps by normalised signature, and renders
failure reports + skill patch proposals for human review.
"""

from jiuwensymbiosis.trace_feedback.analysis import (
    FailureCluster,
    FailureEvidence,
    FailureSignature,
    TraceCorpus,
    TraceRecord,
    build_failure_signature,
    cluster_failures,
    entry_step,
    entry_tool_name,
    extract_failure_evidence,
    is_failed_entry,
    load_trace_corpus,
)
from jiuwensymbiosis.trace_feedback.patches import SkillPatchProposal, propose_skill_patches
from jiuwensymbiosis.trace_feedback.skill_match import apply_skill_matches

__all__ = [
    "TraceRecord",
    "TraceCorpus",
    "FailureSignature",
    "FailureEvidence",
    "FailureCluster",
    "SkillPatchProposal",
    "load_trace_corpus",
    "extract_failure_evidence",
    "build_failure_signature",
    "cluster_failures",
    "is_failed_entry",
    "entry_step",
    "entry_tool_name",
    "propose_skill_patches",
    "apply_skill_matches",
]
