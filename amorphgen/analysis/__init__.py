"""
amorphgen.analysis
-------------------
Structural analysis tools for amorphous structures.

Usage
-----
    from amorphgen.analysis import StructureAnalyser

    sa = StructureAnalyser("output_dir/", cutoff="auto")
    sa.summary()
    sa.plot(output_dir="plots/")

    # Energy ranking from a random-gen log file (no calculator re-evaluation)
    from amorphgen.analysis import rank_from_log, format_log_ranking
    result = rank_from_log("random_structures/random_gen.log")
    print(format_log_ranking(result))

    # Validation against literature reference YAML
    from amorphgen.analysis import validate_against_reference, format_validation_report
    from amorphgen.references import load_reference
    ref = load_reference("a-Ga2O3")   # a shipped name, or a path to your own file
    print(format_validation_report(validate_against_reference(sa, ref)))

    # Multi-ensemble comparison plots (e.g. Random vs Hybrid vs Reference).
    # Each descriptor is saved as its own PNG/PDF/CSV.
    from amorphgen.analysis import EnsembleSpec, compare_ensembles
    compare_ensembles(
        ensembles=[
            EnsembleSpec("Random", "random/*.vasp"),
            EnsembleSpec("Hybrid", "hybrid/*.xyz"),
        ],
        rdf_pairs=[("Si-O", "-"), ("Si-Si", "--"), ("O-O", ":")],
        cn_top_key="Si-O",
        cn_bot_key="O-Si",
        angle_keys=[("O-Si-O", "-"), ("Si-O-Si", "--")],
        exp_density=(2.18, 2.22),
        output_dir="comparison_plots",
        prefix="sio2",
    )
"""

from .analyser import StructureAnalyser
from .convergence import convergence_report
from .sequential import sequential_convergence_report
from .convergence_output import format_convergence_report, save_convergence_report
from .robustness import format_cutoff_robustness, save_cutoff_robustness
from .screening import (screen_structures, validate_screening_config,
                        format_screening_report, write_screening_outputs,
                        mark_screening_analysed)
from .energy import rank_from_log, format_log_ranking
from .oxygen import compute_oxygen_speciation
from .bond_order import compute_bond_order
from .melt_memory import compute_melt_memory, format_melt_memory
from .voids import compute_void_distribution
from .elasticity import compute_elastic_moduli
from .vibrations import compute_vibrational_dos
from .validate import validate_against_reference, format_validation_report
from .experiment import load_experiment, compare_experiment, format_experiment_report
from .xrd import compute_xrd_pattern
from .scattering_output import save_experiment_comparison, save_xrd_pattern
from .comparison_plots import (
    EnsembleSpec,
    compare_ensembles,
    plot_partial_rdf,
    plot_coordination,
    plot_bond_angles,
    plot_density,
)

__all__ = [
    "StructureAnalyser",
    "screen_structures",
    "validate_screening_config",
    "format_screening_report",
    "write_screening_outputs",
    "mark_screening_analysed",
    "convergence_report",
    "sequential_convergence_report",
    "format_convergence_report",
    "save_convergence_report",
    "format_cutoff_robustness",
    "save_cutoff_robustness",
    "compute_oxygen_speciation",
    "compute_bond_order",
    "compute_melt_memory",
    "format_melt_memory",
    "compute_void_distribution",
    "compute_elastic_moduli",
    "compute_vibrational_dos",
    "rank_from_log",
    "format_log_ranking",
    "validate_against_reference",
    "format_validation_report",
    "load_experiment",
    "compare_experiment",
    "format_experiment_report",
    "save_experiment_comparison",
    "compute_xrd_pattern",
    "save_xrd_pattern",
    "EnsembleSpec",
    "compare_ensembles",
    "plot_partial_rdf",
    "plot_coordination",
    "plot_bond_angles",
    "plot_density",
]
