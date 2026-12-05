from src.agents.bundle import CLOSURE_CAVEAT, PLANNING_CAVEAT
from src.agents.intake import ModelUnavailable
from src.agents.narrate import narrate, prompt, template
from tests.agents.test_grounding import CFG, KNOWN, prediction


class Fake:
    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def __call__(self, p):
        self.prompts.append(p)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_the_template_lists_the_busiest_first_with_the_figures_texts_and_caveats():
    t = template([prediction()], CFG)
    assert t.startswith("Saturday 5 December 2026, 5pm to 11pm (stoa-flow-rich v4):")
    assert t.index("Elizabeth Street") < t.index("Flinders Lane")
    assert "peaks at 2,800 people an hour at 7pm (likely 2,100 to 3,500)" in t
    assert "- Degraves Street (pedestrian) is closed." in t
    assert t.endswith(f"{PLANNING_CAVEAT}\n\n{CLOSURE_CAVEAT}")


def test_the_template_says_the_rest_are_on_the_map_past_the_limit():
    cfg = {"narration": {**CFG["narration"], "max_segments": 1}}
    t = template([prediction()], cfg)
    assert "Flinders Lane" not in t and "The other segments are on the map." in t


def test_a_grounded_summary_is_used_with_the_caveats_added_by_code():
    fake = Fake(
        "Elizabeth Street is the busiest, at about 2,800 people an hour at 7pm."
    )
    n = narrate([prediction()], fake, KNOWN, CFG)
    assert n.source == "llm" and n.problems == []
    assert n.text.startswith(fake.answer) and CLOSURE_CAVEAT in n.text
    assert "<results>" in fake.prompts[0] and '"2,800"' in fake.prompts[0]


def test_a_summary_that_fails_the_check_gives_the_template():
    n = narrate([prediction()], Fake("About 18,500 people in all."), KNOWN, CFG)
    assert n.source == "template" and any("18,500" in p for p in n.problems)
    assert n.text == template([prediction()], CFG)


def test_no_model_or_an_unavailable_one_gives_the_template():
    assert narrate([prediction()], None, KNOWN, CFG).source == "template"
    down = narrate([prediction()], Fake(ModelUnavailable("504")), KNOWN, CFG)
    assert down.source == "template" and down.text == template([prediction()], CFG)


def test_the_prompt_holds_texts_and_labels_but_not_segment_ids():
    p = prompt([prediction()])
    assert "Flinders Lane (footway)" in p and '"1,200"' in p and "1-0" not in p
