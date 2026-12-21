"""The reference files for --reference are installed with the package."""
import os

import pytest

from amorphgen.references import list_references, load_reference, reference_path

SHIPPED = ["a-As", "a-Ga2O3", "a-GeO2", "a-InGaZnO4", "a-SiO2", "a-TiO2"]


def test_shipped_references():
    assert list_references() == SHIPPED


@pytest.mark.parametrize("name", SHIPPED)
def test_reference_schema(name):
    ref = load_reference(name)
    assert ref["system"] == name
    assert ref["references"]
    low, high = ref["density"]["expected"]
    assert low < high
    for section, key in (("bond_distances", "expected"), ("coordination", "mean_expected"),
                         ("bond_angles", "expected")):
        for spec in ref.get(section, {}).values():
            low, high = spec[key]
            assert low < high


@pytest.mark.parametrize("name", [
    "a-Ga2O3", "A-GA2O3", "a_Ga2O3", "Ga2O3", "reference_a_Ga2O3.yaml",
    "examples/reference_a_Ga2O3.yaml",
])
def test_name_forms(name):
    assert os.path.basename(reference_path(name)) == "reference_a_Ga2O3.yaml"


def test_own_file_wins(tmp_path):
    own = tmp_path / "a-Ga2O3"
    own.write_text("system: mine\n")
    assert reference_path(str(own)) == str(own)
    assert load_reference(str(own))["system"] == "mine"


def test_unknown_reference():
    with pytest.raises(FileNotFoundError, match="a-TiO2"):
        reference_path("a-Unobtainium")


def test_list_references_cli(capsys, monkeypatch):
    from amorphgen import cli
    monkeypatch.setattr("sys.argv", ["amorphgen", "--list-references"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    for name in SHIPPED:
        assert name in out
