"""Illustrate reference updates with synthetic, already-reviewed records and no model calls."""

from selfshot.method import revise


def episode(number, placements, complete):
    """Each tuple describes a digit, its placement time and a visual verdict."""
    rows = [
        dict(id=f"grasp_{i}", canon=digit, begin=end - 10, open=end - 2, after=end, held=True, review=verdict)
        for i, (digit, end, verdict) in enumerate(placements)
    ]
    return dict(
        episode=f"layout_{number}",
        episode_index=number,
        rows=rows,
        total=placements[-1][1] + 1,
        complete=complete,
        renderable=True,
    )


def main():
    records, state, excluded = [], None, []
    for item in [
        episode(0, [("8", 20, "done"), ("7", 50, "not_done")], False),
        episode(1, [("8", 15, "done"), ("7", 35, "done")], True),
        episode(2, [("8", 15, "done"), ("7", 45, "done")], True),
    ]:
        records.append(item)
        state, excluded, _ = revise(state, excluded, records)
        print(
            f"{item['episode']} -> {state['kind']} reference from {state['sources'][0]} "
            f"({state['shown_done']} placed)"
        )


if __name__ == "__main__":
    main()
