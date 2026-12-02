"""torch-sim batch chunks keep their noise streams across resume (#87)."""

import json
import shutil
from unittest.mock import patch

from ase.build import bulk
from ase.io import write

from amorphgen.pipeline.batch_quench import run_torchsim

CFG = {"seed": 2026, "eq_high": {"ensemble": "NVT", "steps": 2, "T": 300, "timestep": 0.5}}


def _inputs(tmp_path):
    paths = []
    for k in range(4):
        path = tmp_path / f"snapshot_{k:04d}.xyz"
        write(path, bulk("Cu", cubic=True))
        paths.append(str(path))
    return paths


def _tags(inputs, work, **options):
    """Run stage 4 with a stand-in integrator; return the tag of each chunk."""
    tags = []

    def nvt(atoms, model, temperatures, n_steps, **kwargs):
        tags.append(kwargs["tag"])
        return atoms

    with patch("amorphgen.utils.torchsim_engine.build_model", return_value=object()), \
         patch("amorphgen.utils.torchsim_md.batch_nvt", side_effect=nvt):
        run_torchsim(inputs, stages=[4], work_dir=str(work), cfg_override=CFG, **options)
    return tags


def _drop(work, *runs):
    for k in runs:
        shutil.rmtree(work / f"run_{k:04d}")


def test_fresh_chunks_draw_distinct_streams(tmp_path):
    assert _tags(_inputs(tmp_path), tmp_path / "w", batch_size=2) == [0, 2_000_000]


def test_a_resumed_chunk_keeps_its_own_stream(tmp_path):
    inputs, work = _inputs(tmp_path), tmp_path / "w"
    _tags(inputs, work, batch_size=2)
    _drop(work, 2, 3)
    assert _tags(inputs, work, batch_size=2, resume=True) == [2_000_000]


def test_a_larger_batch_size_on_resume_does_not_reuse_chunk_zero(tmp_path):
    inputs, work = _inputs(tmp_path), tmp_path / "w"
    _tags(inputs, work, batch_size=2)
    _drop(work, 2, 3)
    assert _tags(inputs, work, batch_size=4, resume=True) == [2_000_000]


def test_resuming_with_only_the_unfinished_inputs_keeps_their_stream(tmp_path):
    inputs, work = _inputs(tmp_path), tmp_path / "w"
    _tags(inputs, work, batch_size=2)
    _drop(work, 2, 3)
    assert _tags(inputs[2:], work, batch_size=2, resume=True) == [2_000_000]


def test_a_partly_finished_chunk_gets_a_stream_of_its_own(tmp_path):
    inputs, work = _inputs(tmp_path), tmp_path / "w"
    fresh = _tags(inputs, work, batch_size=2)
    _drop(work, 1)
    resumed = _tags(inputs, work, batch_size=2, resume=True)
    assert resumed == [1_000_000]
    assert not set(resumed) & set(fresh)


def test_a_persisted_automatic_batch_size_keeps_the_chunks(tmp_path):
    inputs, work = _inputs(tmp_path), tmp_path / "w"
    work.mkdir()
    (work / "batch_size.json").write_text(json.dumps({"batch_size": 2}))
    assert _tags(inputs, work, batch_size="auto", resume=True) == [0, 2_000_000]
    _drop(work, 2, 3)
    assert _tags(inputs, work, batch_size="auto", resume=True) == [2_000_000]
