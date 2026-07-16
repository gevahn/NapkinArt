from __future__ import annotations

import unittest

from pipeline.animation_planning import (
    DEFAULT_LOCKED_ELEMENTS,
    explicit_motion_plan,
    generic_motion_plan,
    motion_plan_with_llm,
)


class AnimationPlanningTests(unittest.TestCase):
    def test_generic_plan_assigns_cumulative_percentages(self) -> None:
        plan = generic_motion_plan("Hard breathing while hair moves in the breeze", 5)

        self.assertEqual(plan.source, "generic")
        self.assertEqual(len(plan.phases), 5)
        self.assertIn("20%", plan.phases[0])
        self.assertIn("100%", plan.phases[-1])
        self.assertEqual(plan.locked_elements, DEFAULT_LOCKED_ELEMENTS)

    def test_explicit_plan_preserves_phase_order(self) -> None:
        plan = explicit_motion_plan(
            "A controlled inhale",
            ["shoulders rise a little", "shoulders reach their peak"],
        )

        self.assertEqual(plan.source, "manual")
        self.assertEqual(plan.phases, ("shoulders rise a little", "shoulders reach their peak"))

    def test_llm_plan_sorts_phases_and_fills_a_missing_state(self) -> None:
        class FakeLLM:
            def complete_json(self, **kwargs):
                self.kwargs = kwargs
                return {
                    "summary": "A gradual inhale with fixed hands.",
                    "locked_elements": ["water bottle remains at the hip"],
                    "phases": [
                        {"index": 3, "visible_state": "Chest is near peak expansion; bottle remains fixed."},
                        {"index": 1, "visible_state": "Chest begins to expand; bottle remains fixed."},
                    ],
                }

        llm = FakeLLM()
        plan = motion_plan_with_llm("A runner on a trail", "Hard breathing", 3, llm=llm)

        self.assertEqual(plan.source, "llm")
        self.assertEqual(len(plan.phases), 3)
        self.assertIn("begins", plan.phases[0])
        self.assertIn("67%", plan.phases[1])
        self.assertIn("peak expansion", plan.phases[2])
        self.assertIn("water bottle remains at the hip", plan.locked_elements)
        self.assertIn("exactly 3", llm.kwargs["prompt"])
        self.assertIn("chest low and mouth closed", llm.kwargs["system_prompt"])
        self.assertIn("lips only slightly parted", llm.kwargs["system_prompt"])
        self.assertIn("Every phase is sent to the image model by itself", llm.kwargs["system_prompt"])
        self.assertIn("exact screen direction", llm.kwargs["prompt"])
        self.assertIn("Do not\ndescribe clothing", llm.kwargs["system_prompt"])


if __name__ == "__main__":
    unittest.main()
