from pathlib import Path

import yaml
import pytest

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