# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Retired: DDTree is not mounted on the DFlash drafter.

Measured on a DSpark-architecture checkpoint whose Markov and confidence heads
are switched off, drafting through `DFlashSpeculator` produced drafts the target
rejected: ~0% acceptance, versus ~66-74% through `DSparkSpeculator`. So DDTree
rides the DSpark drafter instead; see
`vllm/v1/worker/gpu/spec_decode/dspark/ddtree_speculator.py`.

This module is intentionally empty. It is kept as a tombstone so the reason the
DFlash variant was removed stays discoverable from the path that used to hold it,
and so nothing re-introduces the ~0%-acceptance route.
"""
