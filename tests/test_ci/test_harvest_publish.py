from pathlib import Path

import pytest
import yaml

HARVEST = Path(__file__).parents[2] / ".github" / "workflows" / "harvest.yml"


def test_the_harvest_workflow_loads():
    workflow = yaml.safe_load(HARVEST.read_text(encoding="utf-8"))
    assert "harvest" in workflow["jobs"]



OBSERVATION_STEPS = [
    "Assign every station to its BasinATLAS sub-basin",
    "Harvest daily observations",
    "Per-station flow signatures",
    "Refresh the dataset card",
    "Donor signatures and leave-one-out skill"
]

@pytest.mark.parametrize("name", OBSERVATION_STEPS)
def test_a_step_before_the_publish_may_fail_without_stopping_the_job(name):
    workflow = yaml.safe_load(HARVEST.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["harvest"]["steps"]
    for step in steps:
        if step.get("name", "").startswith(name):
            assert step.get("continue-on-error") is True, f"'{name}' lost continue-on-error"
            return
    raise AssertionError(f"harvest.yml has no step named '{name}'")


FAIL_STEP = "Fail when a scheduled run published nothing"

def test_a_scheduled_run_that_published_nothing_fails():
    workflow = yaml.safe_load(HARVEST.read_text(encoding="utf-8"))
    for step in workflow["jobs"]["harvest"]["steps"]:
        if step.get("name", "").startswith(FAIL_STEP):
            condition = step["if"]
            assert condition.startswith("always()"), "the check must run even after a failed step"
            assert "github.event_name == 'schedule'" in condition, "only scheduled runs must publish"
            assert "env.HF_TOKEN != ''" in condition,"a missing token has its own warning step"
            assert "steps.publish.outcome != 'success'" in condition, "a skipped publish counts as not published"
            assert "exit 1" in step["run"], "the check must turn the run red"
            return
    raise AssertionError(f"harvest.yml has no step named '{FAIL_STEP}'")
