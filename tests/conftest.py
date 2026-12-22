"""Keep all Qt preferences and workspace recovery copies out of the user's profile."""

import pytest


@pytest.fixture(autouse=True)
def isolated_gui_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUTRON_IMAGING_GUI_PROFILE", str(tmp_path / "gui-profile"))
