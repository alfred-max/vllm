# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check `ddtree_logical_mask` against the ancestor table a run actually used.

The mask is a pure function of the visibility bitset and the logical q/kv
indices, so it can be verified without a model or a server: replay the table a
real run logged and compare the mask's verdict with the ancestor sets the table
encodes.

    python tools/ddtree_mask_check.py --anchor-pos 15 \
        --bits 0b00001,0b00011,0b00111,0b01001,0b11001

Exit codes: 0 the mask matches the table, 1 it does not, 2 the check itself failed.
"""

from __future__ import annotations

import argparse
import sys

import torch

from vllm.v1.attention.backends.flex_attention import ddtree_logical_mask


def _expect(
    bits: list[int], width: int, prefix_len: int, kv_len: int
) -> list[list[bool]]:
    """Ancestor visibility: every prefix key, plus the slots this row's bits name.

    Slot 0 is the anchor row, which keeps the causal base mask rather than the
    tree table, so its expectation is "every key up to the anchor".
    """

    rows: list[list[bool]] = []
    for slot in range(width):
        row: list[bool] = []
        for key in range(kv_len):
            if slot == 0:
                row.append(key <= prefix_len)
                continue
            if key < prefix_len:
                row.append(True)
                continue
            key_slot = key - prefix_len
            in_tree = key_slot < width
            row.append(bool((bits[slot] >> key_slot) & 1) if in_tree else False)
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--anchor-pos",
        type=int,
        default=15,
        help="RoPE position of the anchor row (the run's `anchor_pos`).",
    )
    parser.add_argument(
        "--bits",
        default="0b00001,0b00011,0b00111,0b01001,0b11001",
        help="Comma-separated per-slot visibility bitsets, from `DDTree layout`.",
    )
    parser.add_argument(
        "--prefix-keys",
        type=int,
        default=8,
        help="How many prefix keys to include before the anchor row.",
    )
    args = parser.parse_args(argv)

    try:
        bits = [int(text, 0) for text in args.bits.split(",")]
    except ValueError as exc:
        print(f"cannot parse --bits: {exc}", file=sys.stderr)
        return 2
    width = len(bits)
    anchor = args.anchor_pos
    first_key = max(anchor - args.prefix_keys, 0)
    kv_len = anchor + width - first_key
    device = torch.device("cpu")

    try:
        q_idx = torch.arange(anchor, anchor + width, device=device)
        kv_idx = torch.arange(first_key, anchor + width, device=device)
        visible_bits = torch.tensor([bits], dtype=torch.int64, device=device)
        num_tree_tokens = torch.tensor([width - 1], dtype=torch.int64, device=device)
        decode_offset = torch.tensor([anchor], dtype=torch.int64, device=device)
        # A causal base: the anchor row keeps it, so it must be a real causal mask
        # or slot 0 "reads" the whole block and the check reports a false leak.
        base_mask = (
            kv_idx.view(1, 1, 1, -1) <= q_idx.view(1, 1, -1, 1)
        ).expand(1, 1, width, kv_len).clone()
        mask = ddtree_logical_mask(
            base_mask=base_mask,
            q_req=torch.zeros((1, 1, width, 1), dtype=torch.int64, device=device),
            logical_q_idx=q_idx.view(1, 1, width, 1),
            logical_kv_idx=kv_idx.view(1, 1, 1, kv_len),
            decode_offset=decode_offset,
            visible_bits=visible_bits,
            num_tree_tokens=num_tree_tokens,
        )
        actual = mask[0, 0].to(torch.int8).tolist()
    except Exception as exc:  # noqa: BLE001 - report, do not traceback
        print(f"check failed to run: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    expected = _expect(bits, width, anchor - first_key, kv_len)
    header = "".join(
        f"{key % 10}" for key in range(first_key, anchor + width)
    )
    print(f"anchor_pos={anchor} slots={width} prefix_keys={anchor - first_key}")
    print(f"keys from {first_key}: {header}")
    ok = True
    for slot, (want, got) in enumerate(zip(expected, actual)):
        row_ok = want == got
        ok = ok and row_ok
        printed = "".join("1" if value else "." for value in got)
        mark = "ok  " if row_ok else "WRONG"
        print(f"  slot {slot} bits={bits[slot]:0{width}b} {mark} mask={printed}")

    if ok:
        print("\nmask matches the table: every tree row sees the prefix, its "
              "ancestors and itself, and no sibling.")
        return 0
    for slot, (want, got) in enumerate(zip(expected, actual)):
        if want == got:
            continue
        extra = [
            key
            for key, (w, g) in enumerate(zip(want, got))
            if g and not w
        ]
        missing = [
            key
            for key, (w, g) in enumerate(zip(want, got))
            if w and not g
        ]
        if extra:
            print(f"  slot {slot} reads keys it must not see: {extra}")
        if missing:
            print(f"  slot {slot} cannot see keys it must see: {missing}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
