"""What each condition's text says and does not say (prompts.py). The texts are the reported
sessions', word for word; these checks guard the differences between the conditions. No simulator,
no model."""

import pytest

from evo.sim2sim import prompts, settings

CFG = settings.load()
TEXTS = {c: prompts.system_text(c, CFG) for c in ("A", "build", "B", "C", "D", "E", "F")}


def test_the_notes_request_is_in_every_developing_session():
    assert all(prompts.NOTES in TEXTS[c] for c in "BCDF")
    e_notes = prompts.NOTES.replace("feedback\nrounds", "practice\nresults").replace(
        "what the feedback showed", "what practice showed"
    )
    assert prompts.NOTES not in TEXTS["E"] and e_notes in TEXTS["E"]
    assert not any(prompts.NOTES[:40] in TEXTS[c] for c in ("A", "build"))


def test_each_condition_is_told_only_its_own_commands():
    def has(c, sub):
        return f"\n{sub} " in TEXTS[c]

    assert not any(has("A", s) for s in ("save_program", "practice", "submit_target"))
    assert has("B", "submit_target") and not has("B", "practice") and not has("B", "save_world")
    assert has("C", "practice") and not has("C", "save_world") and has("C", "submit_target")
    assert has("D", "save_world") and has("D", "practice") and has("D", "submit_target")
    assert (
        has("E", "save_world")
        and not has("E", "submit_target")
        and "FEEDBACK from an episode in the target" not in TEXTS["E"]
    )
    assert has("F", "save_practice") and has("F", "validate_scene") and not has("F", "save_world")


def test_e_and_f_get_their_own_wording_only():
    assert (
        "This session has no target development evaluations" in TEXTS["E"]
        and "across B/C/D and across submissions" not in TEXTS["E"]
    )
    assert (
        prompts.F_PRIVILEGED in TEXTS["F"]
        and "You are NOT given, and nothing here tells" not in TEXTS["F"]
    )
    assert "across B/C/D/F and across submissions" in TEXTS["F"] and not any(
        "B/C/D/F" in TEXTS[c] for c in "BCDE"
    )
    for c in "EF":
        t = TEXTS[c]
        assert t.count(prompts.AFTER_INTERFACE[c]) == 1
        assert (
            t.index("is a failure if that never happens within the 40 s.")
            < t.index(prompts.AFTER_INTERFACE[c])
            < t.index("Imports: only math")
        )
    assert not any(prompts.AFTER_INTERFACE[x] in TEXTS[c] for x in "EF" for c in "BCD")


def test_the_allowances_are_stated_from_the_settings():
    assert "At most five submissions are allowed, for a maximum of 25 target" in TEXTS["D"]
    b1000 = prompts.system_text("B", dict(CFG, target_submissions=1000))
    assert "At most 1000 submissions are allowed, for a maximum of 5000 target" in b1000
    assert "(300 episodes in all)" in TEXTS["C"] and "(40 episodes in all)" in TEXTS["build"]


def test_the_empty_view_rewording_applies_to_the_builder():
    t = prompts.system_text("build", CFG, empty_view=True)
    assert (
        "the target cell with nothing on the table" in t
        and "estimate from the task's text (the look shows only the empty table)" in t
    )
    with pytest.raises(ValueError):  # (a sentence it rewords must occur exactly once)
        prompts.reword("no such text", prompts.EMPTY_VIEW)
