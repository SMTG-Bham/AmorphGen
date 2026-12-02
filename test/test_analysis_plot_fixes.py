"""rdf_pairs in either order and analysis plot crashes (#69)."""

import csv
import warnings

import matplotlib
import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator

from amorphgen.analysis import StructureAnalyser
from amorphgen.analysis import comparison_plots as cp
from amorphgen.utils import equilibration as eq

matplotlib.use("Agg")


def _sio3():
    return Atoms("SiO3", positions=[[5, 5, 5], [6.65, 5, 5], [3.35, 5, 5], [5, 6.65, 5]],
                 cell=[10] * 3, pbc=True)


def _rdf_header(tmp_path, rdf_pairs):
    a = _sio3()
    StructureAnalyser([a, a.copy()], cutoff=2.0).plot(output_dir=str(tmp_path),
                                                      rdf_pairs=rdf_pairs)
    with open(tmp_path / "analysis_rdf.csv") as handle:
        return next(csv.reader(handle))


def test_rdf_pairs_match_in_either_order_and_keep_their_spelling(tmp_path):
    header = _rdf_header(tmp_path, ["Si-O", "O-O"])
    assert [h for h in header if h.startswith("g(r)")] == ["g(r)_Total", "g(r)_O-O", "g(r)_Si-O"]


def test_a_pair_requested_twice_is_drawn_once(tmp_path):
    header = _rdf_header(tmp_path, ["Si-O", "O-Si"])
    assert [h for h in header if h.startswith("g(r)")] == ["g(r)_Total", "g(r)_Si-O"]


def test_an_absent_pair_is_skipped_with_a_warning(tmp_path):
    with pytest.warns(UserWarning, match="'Si-N' is not an element pair"):
        header = _rdf_header(tmp_path, ["Si-N", "Si-O"])
    assert "g(r)_Si-O" in header and "g(r)_Si-N" not in header


def test_a_stored_none_energy_counts_as_missing():
    a = bulk("Cu", cubic=True)
    a.info["energy"] = None
    b = a.copy()
    b.info["energy"] = -14.0
    text = StructureAnalyser([a, b]).per_structure_summary()
    rows = [line.split() for line in text.splitlines() if line.strip()[:1] in ("0", "1")]
    assert rows[0][2] == "N/A"
    assert float(rows[1][2]) == pytest.approx(-3.5)


def test_compare_ensembles_rejects_an_empty_list(tmp_path):
    with pytest.raises(ValueError, match="at least one ensemble"):
        cp.compare_ensembles([], exp_density=(2.0, 2.2), output_dir=str(tmp_path))


def _energy_frames(energies):
    frames = []
    for energy in energies:
        atoms = Atoms("Cu", positions=[[0, 0, 0]], cell=[3] * 3, pbc=True)
        atoms.calc = SinglePointCalculator(atoms, energy=energy)
        frames.append(atoms)
    return frames


@pytest.mark.parametrize("energies", [[-1, -1.1, -1.2, -1.0, -1.05],
                                      [-1.0] * 9 + [np.nan]])
def test_block_averages_with_too_little_data_plot_a_verdict(energies):
    fig, is_eq, data = eq.plot_block_averages(_energy_frames(energies))
    assert is_eq is None and data["status"] == "insufficient_data"
    assert "INSUFFICIENT DATA" in fig.axes[0].get_title()


def test_rdf_windows_with_fewer_frames_than_windows_use_one_frame_each():
    frames = [bulk("NaCl", "rocksalt", a=5.65, cubic=True)] * 3
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)      # no 0/0 windows
        fig = eq.plot_rdf_time_windows(frames, rmax=3.5, timestep_fs=1.0, frame_stride=100)
    lines = fig.axes[1].lines
    assert [line.get_label() for line in lines] == ["0.0-0.1 ps", "0.1-0.2 ps", "0.2-0.3 ps"]
    assert all(np.isfinite(line.get_ydata()).all() for line in lines)


def test_the_last_rdf_window_keeps_the_trailing_frames():
    frames = [bulk("NaCl", "rocksalt", a=5.65, cubic=True)] * 6
    fig = eq.plot_rdf_time_windows(frames, n_windows=4, rmax=3.5, timestep_fs=1.0,
                                   frame_stride=100)
    labels = [line.get_label() for line in fig.axes[1].lines]
    assert labels == ["0.0-0.1 ps", "0.1-0.2 ps", "0.2-0.3 ps", "0.3-0.6 ps"]


def test_rdf_windows_need_a_frame():
    with pytest.raises(ValueError, match="at least one frame"):
        eq.plot_rdf_time_windows([])


def test_rdf_windows_and_cn_follow_real_frame_times():
    frames = [bulk("NaCl", "rocksalt", a=5.65, cubic=True)] * 8
    times = np.arange(8) * 2.0
    fig = eq.plot_rdf_time_windows(frames, rmax=3.5, time_ps=times)
    assert [line.get_label() for line in fig.axes[0].lines] == [
        "0.0-4.0 ps", "4.0-8.0 ps", "8.0-12.0 ps", "12.0-16.0 ps"]
    centres, _, _ = eq.compute_cn_vs_time(frames, "Na", "Cl", window_size=4, time_ps=times)
    np.testing.assert_allclose(centres, [4.0, 12.0])


def test_convergence_report_plots_with_the_supplied_times(tmp_path, monkeypatch):
    seen = {}
    real_windows, real_cn = eq.plot_rdf_time_windows, eq.plot_cn_vs_time

    def windows(*args, **kwargs):
        seen["windows"] = kwargs.get("time_ps")
        return real_windows(*args, **kwargs)

    def cn(*args, **kwargs):
        seen["cn"] = kwargs.get("time_ps")
        return real_cn(*args, **kwargs)

    monkeypatch.setattr(eq, "plot_rdf_time_windows", windows)
    monkeypatch.setattr(eq, "plot_cn_vs_time", cn)
    frames = [bulk("NaCl", "rocksalt", a=5.65, cubic=True) for _ in range(8)]
    times = np.arange(8) * 2.0
    report = eq.convergence_report(frames, time_ps=times, pairs_cn=[("Na", "Cl", 6.0)],
                                   output_dir=str(tmp_path))
    assert report["total_time_ps"] == pytest.approx(14.0)
    np.testing.assert_allclose(seen["windows"], times)
    np.testing.assert_allclose(seen["cn"], times)


def test_the_unused_log_interval_helper_is_gone():
    assert not hasattr(eq, "_infer_log_interval_ps")
