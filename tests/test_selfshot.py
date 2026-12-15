"""Self-Shot review, reference composition and revision without a model or simulator."""

import unittest

from selfshot import method as P


def row(n, begin, after, review="done", held=True, arm="left"):
    return dict(
        id=f"i{n:02d}",
        index=n,
        arm=arm,
        begin=begin,
        close=begin + 2,
        held=held,
        open=after - 3,
        after=after,
        review=review,
        seen="",
    )


def record(index, rows, complete=False, total=400, renderable=True):
    return dict(
        episode=f"episode_{index:02d}_l{index:03d}",
        episode_index=index,
        rows=rows,
        total=total,
        complete=complete,
        unmet=[] if complete else [dict(requirement="x", state="not_met")],
        renderable=renderable,
        log="",
    )


class Verdict(unittest.TestCase):
    def test_unclear_counts_as_unmet(self):
        met = dict(requirement="a", state="met", seen="", interactions="")
        self.assertTrue(P.verdict([met, met])["complete"])
        out = P.verdict(
            [met, dict(met, requirement="b", state="unclear"), dict(met, requirement="c", state="not_met")]
        )
        self.assertFalse(out["complete"])
        self.assertEqual(
            out["unmet"], [dict(requirement="b", state="unclear"), dict(requirement="c", state="not_met")]
        )

    def test_no_requirement_is_not_complete(self):
        self.assertFalse(P.verdict([])["complete"])

    def test_only_requirements_about_the_objects_decide(self):
        met = dict(
            requirement="the 8 is on the first pad", about="objects", state="met", seen="", interactions=""
        )
        home = dict(requirement="return to origin", about="robot", state="not_met", seen="", interactions="")
        out = P.verdict([met, home])
        self.assertEqual(
            (out["complete"], out["unmet"], out["not_counted"]),
            (True, [], [dict(requirement="return to origin", state="not_met")]),
        )
        self.assertFalse(P.verdict([dict(met, state="unclear"), dict(home, state="met")])["complete"])
        self.assertFalse(P.verdict([dict(home, state="met")])["complete"])  # nothing counted: never complete


class Compose(unittest.TestCase):
    def test_nothing_to_show(self):
        self.assertIsNone(P.compose([record(0, [row(1, 10, 40, "not_reviewed", held=False)])]))

    def test_held_only_takes_the_episode_with_the_most_held(self):
        a = record(0, [row(1, 10, 40, "not_done")])
        b = record(1, [row(1, 10, 40, "not_done"), row(2, 60, 90, "unsure")])
        out = P.compose([a, b])
        self.assertEqual(
            (out["kind"], out["parts"], out["rank"], out["shown_done"]),
            ("held", [[b["episode"], ["i01", "i02"]]], [0, 0], 0),
        )

    def test_steps_show_the_base_episode_with_faster_same_steps_from_others(self):
        # version 5: the base completed the most steps; another episode's interaction replaces one only for the same step
        def canon(r, k):
            return dict(r, canon=k)

        a = record(0, [canon(row(1, 10, 40), "k1"), canon(row(2, 40, 120), "k2")])
        b = record(
            1, [canon(row(1, 10, 60), "k2"), canon(row(2, 60, 100), "k1"), canon(row(3, 100, 130), "k3")]
        )
        out = P.compose([a, b])
        self.assertEqual(out["kind"], "steps")
        # base b: its k2 (60 steps) beats a's k2 (83), a's k1 (40) beats b's k1 (43); b's order k2, k1, k3
        self.assertEqual(
            out["parts"], [[b["episode"], ["i01"]], [a["episode"], ["i01"]], [b["episode"], ["i03"]]]
        )
        self.assertEqual(
            (out["rank"], out["shown_done"], out["sources"]), ([0, 3], 3, [a["episode"], b["episode"]])
        )
        # without matched steps nothing is replaced: the base alone
        plain = P.compose([record(0, [row(1, 10, 20)]), record(1, [row(1, 10, 60), row(2, 60, 100)])])
        self.assertEqual(plain["parts"], [["episode_01_l001", ["i01", "i02"]]])

    def test_base_ties_go_to_the_earlier_end_and_step_ties_to_the_episode_in_use(self):
        a = record(0, [row(1, 10, 40), row(2, 40, 90)])
        b = record(1, [row(1, 10, 40), row(2, 40, 90)])
        self.assertEqual(P.compose([a, b])["parts"], [[a["episode"], ["i01", "i02"]]])
        c = record(2, [row(1, 10, 30), row(2, 30, 80)])  # ends earlier: the base
        self.assertEqual(P.compose([a, b, c])["parts"], [[c["episode"], ["i01", "i02"]]])

        def k(r, x):
            return dict(r, canon=x)

        d = record(3, [k(row(1, 10, 40), "k1"), k(row(2, 40, 90), "k2")])
        e = record(4, [k(row(1, 10, 30), "k1"), row(2, 40, 60, "not_done"), k(row(3, 60, 110), "k2")])
        # the base is d (earlier end); e is faster on k1 (30 < 40); k2 costs 53 in both: it stays with e, already in use
        self.assertEqual(P.compose([d, e])["parts"], [[e["episode"], ["i01", "i03"]]])

    def test_a_step_is_never_shown_twice_and_the_bar_is_one_episodes_count(self):
        # pack_objects_into_box after layout 1 (version 4 showed the toothbrush twice and claimed 4 steps): layout 0 put the
        # toothbrush in (its s3), layout 1 the shoe, the car and the toothbrush (its s1, s2, s4)
        def k(r, x):
            return dict(r, canon=x)

        l0 = record(0, [k(row(7, 300, 422), "k3")], total=1200)
        l1 = record(
            1, [k(row(1, 40, 165), "k4"), k(row(6, 285, 385), "k2"), k(row(16, 745, 844), "k3")], total=1200
        )
        out = P.compose([l0, l1])
        self.assertEqual(out["shown_done"], 3)
        shown = [(name, rid) for name, ids in out["parts"] for rid in ids]
        self.assertEqual(len(shown), 3)
        # the toothbrush once, from layout 0 (422 steps since a gripper last reopened, layout 1 needed 462)
        self.assertEqual(shown, [(l1["episode"], "i01"), (l1["episode"], "i06"), (l0["episode"], "i07")])
        # one source episode's interactions are listed in the order they happened, even when the base did them the other way
        fast = record(
            2,
            [k(row(3, 100, 150), "k2"), row(5, 300, 400, "not_done"), k(row(9, 410, 500), "k4")],
            total=1200,
        )
        out = P.compose([l0, l1, fast])
        self.assertEqual(out["parts"], [[fast["episode"], ["i03", "i09"]], [l0["episode"], ["i07"]]])
        self.assertEqual(out["shown_done"], 3)

    def test_merge_steps_adds_unknown_and_never_reuses_an_id_twice(self):
        table = [dict(id="k1", name="hammer in the box"), dict(id="k2", name="toy car in the box")]
        steps = {
            "s1": "the car in the box",
            "s2": "the toothbrush in the box",
            "s3": "the hammer",
            "s4": "the shoe",
        }
        mapping, new = P.merge_steps(table, steps, {"s1": "k2", "s2": "new", "s3": "k1", "s4": "k1"})
        self.assertEqual(mapping, {"s1": "k2", "s2": "k3", "s3": "k1", "s4": "k4"})
        self.assertEqual([t["id"] for t in new], ["k1", "k2", "k3", "k4"])
        self.assertEqual(len(table), 2)  # the table passed in is not changed
        first, start = P.merge_steps([], {"s2": "b", "s1": "a"}, {})
        self.assertEqual(
            (first, start), ({"s1": "k1", "s2": "k2"}, [dict(id="k1", name="a"), dict(id="k2", name="b")])
        )

    def test_with_steps_aligns_each_episode_once_and_marks_done_rows(self):
        calls = []

        def fake(work, instruction, table, steps):
            calls.append(sorted(steps))
            return P.merge_steps(table, steps, {s: t["id"] for s, t in zip(sorted(steps), table)})

        original, P.align_steps = P.align_steps, fake
        try:
            a = dict(record(0, [dict(row(1, 10, 40), step="s1")]), steps={"s1": "x"})
            b = dict(
                record(1, [dict(row(1, 10, 40), step="s2"), dict(row(2, 40, 90), step="s1")]),
                steps={"s1": "x", "s2": "y"},
            )
            state = P.with_steps("/nonexistent", [a, b], None)
            self.assertEqual(
                state["maps"], {a["episode"]: {"s1": "k1"}, b["episode"]: {"s1": "k1", "s2": "k2"}}
            )
            self.assertEqual([x["canon"] for x in b["rows"]], ["k2", "k1"])
            c = dict(record(2, []), steps={})
            again = P.with_steps("/nonexistent", [dict(a), dict(b), c], state)
            self.assertEqual(len(calls), 3)  # a and b were not aligned again
            self.assertEqual(again["table"], state["table"])
        finally:
            P.align_steps = original

    def test_complete_takes_the_earliest_end_of_the_last_done_interaction(self):
        a = record(0, [row(1, 10, 40), row(2, 40, 300)], complete=True, total=320)
        b = record(
            1, [row(1, 10, 40), row(2, 40, 200), row(3, 210, 240, "not_done")], complete=True, total=390
        )
        c = record(2, [row(1, 10, 40), row(2, 40, 90), row(3, 90, 120)])  # more done, but not complete
        out = P.compose([a, b, c])
        self.assertEqual(
            (out["kind"], out["parts"], out["rank"], out["shown_done"]),
            ("complete", [[b["episode"], ["i01", "i02"]]], [1, -200], 2),
        )

    def test_complete_without_a_done_interaction_or_unrenderable_is_no_source(self):
        a = record(0, [row(1, 10, 40, "not_done")], complete=True)
        b = record(1, [row(1, 10, 40), row(2, 50, 80)], complete=True, renderable=False)
        c = record(2, [row(1, 10, 40)])
        self.assertEqual(P.compose([a, b, c])["parts"], [[c["episode"], ["i01"]]])

    def test_ending_is_the_last_four_whole_chunks_after_the_last_done_interaction(self):
        chunks = {s: None for s in range(0, 300, 15)}
        self.assertEqual(
            P.ending(chunks, 15, 300, 100), [225, 240, 255, 270]
        )  # 285 would end past the last observation
        self.assertEqual(P.ending(chunks, 15, 300, 250), [255, 270])
        self.assertEqual(P.ending(chunks, 15, 300, 290), [])


class Revise(unittest.TestCase):
    def test_first_self_shot_then_only_a_strictly_higher_rank_replaces_it(self):
        e0 = record(0, [row(1, 10, 40)])
        state, aside, info = P.revise(None, [], [e0])
        self.assertEqual((state["kind"], state["misses"], aside), ("steps", 0, []))
        state["built"] = e0["episode"]
        e1 = record(1, [row(1, 10, 20)])  # a faster step 1, but no more completed interactions: no change
        kept, _, info = P.revise(state, [], [e0, e1])
        self.assertEqual(
            (kept["parts"], kept["built"], info["decision"]),
            (state["parts"], e0["episode"], "the self-shot stays in force"),
        )
        e2 = record(2, [row(1, 10, 40), row(2, 40, 90)])
        new, _, _ = P.revise(kept, [], [e0, e1, e2])
        self.assertEqual(new["rank"], [0, 2])
        self.assertNotIn("built", new)
        e3 = record(3, [row(1, 10, 40)], complete=True)
        new2, _, _ = P.revise(dict(new, built="x"), [], [e0, e1, e2, e3])
        self.assertEqual((new2["kind"], new2["rank"]), ("complete", [1, -40]))
        e4 = record(
            4, [row(1, 10, 60)], complete=True
        )  # complete but its last done interaction ended later: no change
        kept2, _, _ = P.revise(dict(new2, built="y"), [], [e0, e1, e2, e3, e4])
        self.assertEqual(kept2["built"], "y")

    def test_a_miss_is_incomplete_and_fewer_completed_than_shown(self):
        e0 = record(0, [row(1, 10, 40), row(2, 40, 90)])
        state = dict(P.compose([e0]), misses=0, built=e0["episode"])
        self.assertEqual(state["kind"], "steps")
        same = record(1, [row(1, 10, 40), row(2, 40, 90)])  # incomplete but as many completed: not a miss
        self.assertEqual(P.revise(state, [], [e0, same])[0]["misses"], 0)
        fewer = record(1, [row(1, 10, 40)])
        self.assertEqual(P.revise(state, [], [e0, fewer])[0]["misses"], 1)
        done_none = record(1, [], complete=True)  # judged complete: never a miss
        self.assertEqual(P.revise(dict(state, misses=2), [], [e0, done_none])[0]["misses"], 0)

    def test_against_a_complete_self_shot_every_incomplete_episode_is_a_miss(self):
        # build_tower example: the self-shot showed the whole task and the task was not completed
        e0 = record(0, [row(1, 10, 40), row(2, 40, 90)], complete=True)
        state = dict(P.compose([e0]), misses=0, built=e0["episode"])
        self.assertEqual(state["kind"], "complete")
        same = record(1, [row(1, 10, 40), row(2, 40, 90)])  # as many completed steps, judged incomplete
        self.assertEqual(P.revise(state, [], [e0, same])[0]["misses"], 1)
        more = record(1, [row(1, 10, 40), row(2, 40, 90), row(3, 90, 120)])
        self.assertEqual(P.revise(state, [], [e0, more])[0]["misses"], 1)
        solved = record(
            1, [row(1, 10, 40), row(2, 40, 95)], complete=True
        )  # ends later: no change, and the run is reset
        kept, _, info = P.revise(dict(state, misses=2), [], [e0, solved])
        self.assertEqual((kept["misses"], kept["built"]), (0, e0["episode"]))

    def test_three_misses_in_a_row_set_the_sources_aside(self):
        e0 = record(0, [row(1, 10, 40), row(2, 40, 90)], complete=True)
        state, records = dict(P.compose([e0]), misses=0, built=e0["episode"]), [e0]
        for k in (1, 2):
            records.append(record(k, [row(1, 10, 40)]))
            state, aside, info = P.revise(state, [], records)
            self.assertEqual((state["misses"], aside, state["kind"]), (k, [], "complete"))
        records.append(record(3, [row(1, 10, 30)]))
        state, aside, info = P.revise(state, [], records)
        self.assertEqual(aside, [e0["episode"]])
        self.assertTrue(info["probation_failed"])
        self.assertEqual(
            (state["kind"], state["sources"], state["misses"]), ("steps", [records[3]["episode"]], 0)
        )
        self.assertNotIn("built", state)
        # the episode set aside never comes back, even though it would rank highest
        later = records + [record(4, [row(1, 10, 25)])]
        again, aside2, _ = P.revise(dict(state, built="z"), aside, later)
        self.assertEqual((again["built"], aside2), ("z", [e0["episode"]]))

    def test_a_non_miss_resets_the_run_and_an_empty_pool_empties_the_context(self):
        e0 = record(0, [row(1, 10, 40)])
        state = dict(P.compose([e0]), misses=2, built=e0["episode"])
        ok = record(1, [row(1, 10, 40)])
        self.assertEqual(P.revise(state, [], [e0, ok])[0]["misses"], 0)
        bad = record(1, [row(1, 10, 40, "not_done", held=False)])
        new, aside, info = P.revise(state, [], [e0, bad])
        self.assertIsNone(new)
        self.assertEqual(aside, [e0["episode"]])


class Held(unittest.TestCase):
    def test_held_is_a_stalled_finger_opening_whatever_the_rise(self):
        # the first reviewed episode of the first stream: digits carried 1 to 4 cm above the table
        self.assertTrue(P.held(0.30, 0.01))
        self.assertTrue(P.held(0.44, 0.03))
        self.assertFalse(P.held(0.0, 0.04))  # closed on nothing
        self.assertFalse(P.held(0.04, 0.20))


class InterruptedActions(unittest.TestCase):
    def test_the_result_scene_stops_before_the_same_gripper_closes_again(self):
        # layout 6 of the grasp-center stream: i05 right opened at 158, its scene was taken at 198, after i06 (closed 165) had opened at 192
        found = [
            dict(arm="right", begin=140, close=145, open=158, after=198, index=5),
            dict(arm="left", begin=150, close=152, open=170, after=210, index=6),
            dict(arm="right", begin=162, close=165, open=192, after=197, index=7),
            dict(arm="right", begin=300, close=302, open=None, after=400, index=8),
        ]
        P.settle(found)
        self.assertEqual(
            [(x["after"], x.get("after_uncut")) for x in found],
            [(162, 198), (210, None), (197, None), (400, None)],
        )
        again = [
            dict(arm="left", begin=10, close=12, open=30, after=70, index=1),
            dict(arm="left", begin=30, close=31, open=50, after=90, index=2),
        ]
        self.assertEqual(P.settle(again)[0]["after"], 30)  # never before the gripper opened

    def test_done_counts_required_steps_not_interactions(self):
        steps = dict(s1="the 3 on the fourth pad", s2="the 4 on the third pad")

        def v(verdict, step):
            return dict(verdict=verdict, seen="", step=step)

        out = P.once_per_step(
            dict(
                i01=v("done", "s2"),
                i15=v("done", "s1"),
                i16=v("not_done", "s1"),
                i17=v("done", "s1"),
                i20=v("done", "none"),
                i21=v("done", "s2"),
                i22=v("done", "s9"),
            ),
            steps,
        )
        self.assertEqual(
            {k: x["verdict"] for k, x in out.items()},
            dict(i01="redone", i15="redone", i16="not_done", i17="done", i20="done", i21="done", i22="done"),
        )
        self.assertEqual(
            (out["i01"]["redone_by"], out["i15"]["redone_by"], out["i20"]["step"], out["i22"]["step"]),
            ("i21", "i17", None, None),
        )
        # a redone interaction is not in D_e: five digits placed with two re-placements count five
        rows = [
            row(n, 10 * n, 10 * n + 9, review)
            for n, review in enumerate(["redone", "done", "done", "redone", "done", "done", "done"], 1)
        ]
        self.assertEqual(len(P.done(record(0, rows))), 5)

    def test_an_interrupted_first_chunk_opens_the_episode_with_the_rows_executed_at_its_first_steps(self):
        whole = [[float(k)] * 14 for k in range(15)]
        self.assertIs(P.opening(dict(chunks={0: whole}, executed={})), whole)
        # the first chunk stopped after 13 rows; the next chunk was issued at step 13 and executed whole
        executed = {t: [float(t)] * 14 for t in range(13)}
        executed.update({13 + k: [100.0 + k] * 14 for k in range(15)})
        rows = P.opening(dict(chunks={13: whole}, executed=executed))
        self.assertEqual([r[0] for r in rows], [float(t) for t in range(13)] + [100.0, 101.0])
        self.assertIsNone(
            P.opening(dict(chunks={13: whole}, executed={t: [0.0] * 14 for t in range(13)}))
        )  # steps 13, 14 unknown
        self.assertIsNone(P.opening(dict(chunks={}, executed=executed)))
        self.assertIsNone(P.opening(dict(chunks={15: whole})))  # an episode read before `executed` existed


class LiveMemory(unittest.TestCase):
    def test_empty_context_is_zero_shot_and_a_self_shot_takes_the_one_shot_budget(self):
        self.assertEqual(
            (P.live_anchors(None), P.live_anchors("episode_00_l000/learning/self_reference")), (25, 12)
        )

    def test_trace_judge_requires_visible_evidence(self):
        self.assertEqual((P.REVIEW_VERSION, P.JUDGE_VARIANT), (9, "trace"))
        text = P.prompts.EPISODE_JUDGE_TRACE
        self.assertIn("last scene that shows that object clearly", text)
        self.assertIn("is not evidence that it reached the required place", text)

    def test_a_requirement_about_the_means_is_recorded_and_not_counted(self):
        met = dict(
            requirement="all four bottles are inside the dustbin",
            about="objects",
            state="met",
            seen="",
            interactions="",
        )
        handover = dict(
            requirement="use a handover for the right-side bottles",
            about="means",
            state="not_met",
            seen="",
            interactions="",
        )
        out = P.verdict([met, handover])
        self.assertTrue(out["complete"])
        self.assertEqual(
            out["not_counted"], [dict(requirement=handover["requirement"], state="not_met", about="means")]
        )
        self.assertFalse(P.verdict([dict(met, state="unclear"), dict(handover, state="met")])["complete"])
        self.assertFalse(P.verdict([handover])["complete"])  # nothing counted: not complete
        labels = P.judge_schema()["properties"]["requirements"]["items"]["properties"]["about"]["enum"]
        self.assertEqual(labels, ["objects", "robot", "means"])

    def test_trace_rows_takes_the_last_two_reviewed_interactions_of_every_step(self):
        rows = [
            dict(row(1, 10, 30), step="s1"),
            dict(row(2, 40, 60, review="not_done"), step="s2"),
            dict(row(3, 70, 90, review="redone", arm="right"), step="s2"),
            dict(row(4, 100, 120), step="s2"),
            dict(row(5, 130, 150, review="not_reviewed", held=False)),
            dict(row(6, 160, 180, review="unsure")),
            dict(row(7, 190, 210), step="s3"),
        ]
        self.assertEqual([r["id"] for r in P.trace_rows(rows)], ["i01", "i03", "i04", "i07"])
        self.assertEqual([r["id"] for r in P.trace_rows(rows, cap=2)], ["i04", "i07"])
        self.assertEqual(P.trace_rows([dict(row(1, 10, 30, review="unfinished"), step="s1", open=None)]), [])

    def test_an_episode_judged_again_is_read_with_the_new_verdict(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as d:
            learning = Path(d) / "episode_00_l000" / "learning"
            learning.mkdir(parents=True)
            (learning / "assessment.json").write_text(
                json.dumps(dict(interactions=[row(1, 10, 30)], total=100, instruction="x", steps={}))
            )
            old = dict(
                episode="episode_00_l000",
                episode_index=0,
                log="",
                renderable=True,
                judgement=dict(
                    complete=False,
                    unmet=[dict(requirement="in the bin", state="unclear")],
                    judge_variant="pieces",
                ),
            )
            self.assertFalse(P.record_of(d, old)["complete"])
            again = P.record_of(d, old, dict(complete=True, unmet=[], judge_variant="trace"))
            self.assertTrue(again["complete"])
            self.assertEqual(again["unmet"], [])
            # nothing is judged again when the recorded or the carried judgement already comes from the Judge in force
            same = dict(old, judgement=dict(old["judgement"], judge_variant=P.JUDGE_VARIANT))
            self.assertEqual(P.rejudge_earlier(Path(d) / "w", d, [same], None, "doc"), ({}, []))
            carried = {"episode_00_l000": dict(complete=True, unmet=[], judge_variant=P.JUDGE_VARIANT)}
            self.assertEqual(P.rejudge_earlier(Path(d) / "w", d, [old], carried, "doc"), (carried, []))


class Strokes(unittest.TestCase):
    """A run of down-and-up strokes of one hand with the gripper unchanged is an interaction,
    in an episode that has no gripper interaction to review (pressing buttons)."""

    def episode(self, z_left, command_left=None, xy_left=None):
        total = len(z_left)
        xy_left = xy_left or [(0.0, 0.0)] * total
        states = {
            t: dict(left_ee_pose=[xy_left[t][0], xy_left[t][1], z_left[t]], right_ee_pose=[0.5, 0.0, 0.9])
            for t in range(total)
        }
        return dict(
            total=total,
            states=states,
            height=dict(left=z_left, right=[0.9] * total),
            command=dict(left=command_left or [0.0] * (total - 1), right=[1.0] * (total - 1)),
        )

    def press(self, n, low=0.80, high=0.85):
        return sum(([high, (high + low) / 2, low, (high + low) / 2] for _ in range(n)), []) + [high]

    def test_presses_at_one_place_are_one_run_with_their_count(self):
        z = [0.92, 0.90, 0.87] + self.press(3) + [0.85] * 3
        runs = P.strokes(self.episode(z))
        self.assertEqual([(r["arm"], r["kind"], r["strokes"]) for r in runs], [("left", "strokes", 3)])
        r = runs[0]
        self.assertEqual((z[r["held"]], z[r["release"]]), (0.80, 0.80))
        self.assertTrue(r["begin"] < r["held"] <= r["release"] < r["open"] == r["after"])
        self.assertEqual(P.judge_frames(r, len(z)), (r["begin"], r["held"], r["after"]))

    def test_another_place_or_a_long_pause_starts_a_new_run(self):
        z = self.press(2) + self.press(3)[1:]
        xy = [(0.0, 0.0)] * 8 + [(0.10, 0.0)] * (
            len(z) - 8
        )  # the hand moved 10 cm sideways after two presses
        self.assertEqual([r["strokes"] for r in P.strokes(self.episode(z, xy_left=xy))], [2, 3])
        z = (
            self.press(1) + [0.85] * (P.STROKE_GAP + 5) + self.press(1)[1:]
        )  # the same button again much later
        self.assertEqual([r["strokes"] for r in P.strokes(self.episode(z))], [1, 1])

    def test_a_dip_on_the_way_is_not_counted_and_the_other_hand_ends_a_run(self):
        z = [0.92, 0.90, 0.87, 0.85, 0.84, 0.83, 0.84, 0.85] + self.press(3)[
            1:
        ]  # a 2 cm dip that stops 3 cm short, then three presses
        self.assertEqual([r["strokes"] for r in P.strokes(self.episode(z))], [3])
        e = self.episode(self.press(1) + [0.85] * 8 + self.press(1)[1:])  # left presses twice, close in time
        self.assertEqual([r["strokes"] for r in P.strokes(e)], [2])
        e["height"]["right"] = (
            [0.9] * 6 + [0.86, 0.80, 0.86, 0.9] + [0.9] * (e["total"] - 10)
        )  # ... but the right hand pressed in between
        for t in range(e["total"]):
            e["states"][t]["right_ee_pose"][2] = e["height"]["right"][t]
        self.assertEqual(
            [(r["arm"], r["strokes"]) for r in P.strokes(e)], [("left", 1), ("right", 1), ("left", 1)]
        )

    def test_a_grasp_or_a_release_at_the_lowest_point_is_not_a_stroke(self):
        z = [0.92, 0.88, 0.84, 0.80, 0.84, 0.88, 0.92]
        closing = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]  # the gripper closes at the lowest point: a pick
        self.assertEqual(P.strokes(self.episode(z, command_left=closing)), [])
        self.assertEqual(
            len(P.strokes(self.episode(z, command_left=[1.0] * 6))), 1
        )  # an open hand pushing down: a stroke
        self.assertEqual(
            P.strokes(self.episode([0.92, 0.915, 0.91, 0.915, 0.92])), []
        )  # one centimetre is not a stroke

    def test_the_judges_are_told_about_strokes_only_when_there_is_one(self):
        closure, run = (
            dict(row(1, 10, 30), step="s1"),
            dict(row(2, 40, 60), step="s2", kind="strokes", strokes=4, release=55),
        )
        self.assertEqual(P.episode_instructions([closure]), P.prompts.EPISODE_JUDGE_TRACE)
        self.assertTrue(P.episode_instructions([closure, run]).endswith(P.prompts.STROKES_EPISODE))


if __name__ == "__main__":
    unittest.main()
