"""Tests for lead optimization pipeline."""

import csv
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
from rdkit import Chem

from lead_opt import (
    generate_rgroup_analogs,
    generate_bioisostere_analogs,
    generate_ring_swap_analogs,
    generate_fragment_growing_analogs,
    deduplicate_by_inchikey,
    filter_analogs,
    passes_ro5,
    has_reactive_groups,
    diff_ifps,
    generate_hypothesis,
    write_summary_csv,
    write_improved_smi,
    write_html_report,
    mol_to_svg,
    RGROUPS,
    BIOISOSTERES,
)


# ---------------------------------------------------------------------------
# Analog generation tests
# ---------------------------------------------------------------------------

class TestRGroupEnumeration:
    def test_generates_analogs_from_aspirin(self):
        """R-group enumeration should produce analogs from aspirin scaffold."""
        mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
        analogs = generate_rgroup_analogs(mol)
        assert len(analogs) > 0
        # All should be valid SMILES
        for smi in analogs:
            assert Chem.MolFromSmiles(smi) is not None, f"Invalid SMILES: {smi}"

    def test_generates_unique_analogs(self):
        """Analogs should differ from parent."""
        mol = Chem.MolFromSmiles("c1ccccc1")  # benzene
        analogs = generate_rgroup_analogs(mol)
        parent_smi = Chem.MolToSmiles(mol)
        for smi in analogs:
            assert smi != parent_smi

    def test_rgroup_library_coverage(self):
        """R-group library should have at least 10 substituents."""
        assert len(RGROUPS) >= 10


class TestBioisostereReplacement:
    def test_cooh_to_tetrazole(self):
        """COOH should be replaceable with tetrazole."""
        mol = Chem.MolFromSmiles("c1ccccc1C(=O)O")  # benzoic acid
        analogs = generate_bioisostere_analogs(mol)
        assert len(analogs) > 0

    def test_phenyl_to_pyridyl(self):
        """Phenyl ring should be replaceable with pyridyl."""
        mol = Chem.MolFromSmiles("c1ccc(cc1)O")  # phenol
        analogs = generate_bioisostere_analogs(mol)
        assert len(analogs) > 0

    def test_bioisostere_dict_coverage(self):
        """Bioisostere dict should cover key replacements."""
        assert len(BIOISOSTERES) >= 4
        assert "C(=O)O" in BIOISOSTERES  # COOH
        assert "c1ccccc1" in BIOISOSTERES  # phenyl


class TestRingSwap:
    def test_six_to_five_ring(self):
        """Should attempt 6→5 ring contraction."""
        mol = Chem.MolFromSmiles("C1CCCCC1")  # cyclohexane
        analogs = generate_ring_swap_analogs(mol)
        # May or may not produce valid results, but should not crash
        for smi in analogs:
            assert Chem.MolFromSmiles(smi) is not None

    def test_five_to_six_ring(self):
        """Should attempt 5→6 ring expansion."""
        mol = Chem.MolFromSmiles("C1CCCC1")  # cyclopentane
        analogs = generate_ring_swap_analogs(mol)
        for smi in analogs:
            assert Chem.MolFromSmiles(smi) is not None


class TestFragmentGrowing:
    def test_generates_fragments(self):
        """Fragment growing should add small groups."""
        mol = Chem.MolFromSmiles("c1ccccc1")  # benzene
        analogs = generate_fragment_growing_analogs(mol)
        assert len(analogs) > 0
        for smi in analogs:
            assert Chem.MolFromSmiles(smi) is not None


# ---------------------------------------------------------------------------
# Filtering tests
# ---------------------------------------------------------------------------

class TestFiltering:
    def test_ro5_pass(self):
        """Small drug-like molecules should pass Ro5."""
        mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")  # aspirin
        assert passes_ro5(mol) is True

    def test_ro5_fail(self):
        """Large molecules should fail Ro5."""
        # Huge MW molecule
        mol = Chem.MolFromSmiles("C" * 60)
        assert passes_ro5(mol) is False

    def test_reactive_acyl_halide(self):
        """Acyl halides should be flagged as reactive."""
        mol = Chem.MolFromSmiles("CC(=O)Cl")
        assert has_reactive_groups(mol) is True

    def test_non_reactive(self):
        """Simple drug-like molecules should not be flagged."""
        mol = Chem.MolFromSmiles("c1ccccc1O")  # phenol
        assert has_reactive_groups(mol) is False

    def test_filter_analogs_removes_invalid(self):
        """Filter should remove invalid SMILES and Ro5 violations."""
        smiles_list = [
            "c1ccccc1O",       # valid, passes
            "INVALID_SMILES",  # invalid
            "CC(=O)Cl",        # reactive
        ]
        valid = filter_analogs(smiles_list)
        assert len(valid) >= 1
        valid_smiles = [s for s, m in valid]
        assert "INVALID_SMILES" not in valid_smiles


class TestDeduplication:
    def test_dedup_removes_duplicates(self):
        """Same molecule in different notation should be deduplicated."""
        smiles = [
            "c1ccccc1",    # benzene
            "C1=CC=CC=C1", # benzene (different notation)
            "CCO",         # ethanol
        ]
        unique = deduplicate_by_inchikey(smiles)
        assert len(unique) == 2


# ---------------------------------------------------------------------------
# IFP diff and hypothesis tests
# ---------------------------------------------------------------------------

class TestIFPDiff:
    def test_new_interactions(self):
        """New interactions in analog should be detected."""
        parent = {"HBond-Asp189": True, "Hydrophobic-Val213": True}
        analog = {"HBond-Asp189": True, "Hydrophobic-Val213": True, "PiStack-Phe128": True}
        diff = diff_ifps(parent, analog)
        assert "PiStack-Phe128" in diff["new"]
        assert len(diff["lost"]) == 0
        assert len(diff["retained"]) == 2

    def test_lost_interactions(self):
        """Lost interactions should be detected."""
        parent = {"HBond-Asp189": True, "Hydrophobic-Val213": True}
        analog = {"HBond-Asp189": True}
        diff = diff_ifps(parent, analog)
        assert "Hydrophobic-Val213" in diff["lost"]
        assert "HBond-Asp189" in diff["retained"]

    def test_empty_ifps(self):
        """Should handle empty IFPs."""
        diff = diff_ifps({}, {})
        assert diff["new"] == []
        assert diff["lost"] == []
        assert diff["retained"] == []

    def test_all_new(self):
        """When parent has no interactions, all analog interactions are new."""
        diff = diff_ifps({}, {"HBond-Gly216": True, "PiStack-Phe128": True})
        assert len(diff["new"]) == 2
        assert len(diff["lost"]) == 0


class TestHypothesisGeneration:
    def test_basic_hypothesis(self):
        """Hypothesis should include score improvement and interaction changes."""
        ifp_diff = {
            "new": ["HBond-Asp189", "PiStack-Phe128"],
            "lost": ["Hydrophobic-Val213"],
            "retained": ["HBond-Gly216"],
        }
        hyp = generate_hypothesis(1.5, ifp_diff)
        assert "1.5 kcal/mol" in hyp
        assert "HBond-Asp189" in hyp
        assert "PiStack-Phe128" in hyp
        assert "Hydrophobic-Val213" in hyp
        assert "Retained" in hyp

    def test_hypothesis_no_changes(self):
        """Hypothesis with no interaction changes should still mention score."""
        ifp_diff = {"new": [], "lost": [], "retained": ["HBond-Gly216"]}
        hyp = generate_hypothesis(0.5, ifp_diff)
        assert "0.5 kcal/mol" in hyp

    def test_hypothesis_only_new(self):
        """Hypothesis with only new interactions."""
        ifp_diff = {"new": ["HBond-Asp189"], "lost": [], "retained": []}
        hyp = generate_hypothesis(2.0, ifp_diff)
        assert "New interactions" in hyp
        assert "Lost" not in hyp


# ---------------------------------------------------------------------------
# Report generation tests
# ---------------------------------------------------------------------------

class TestReportGeneration:
    def _sample_results(self):
        return [
            {"smiles": "c1ccccc1O", "name": "analog_1", "parent_score": -7.0,
             "analog_score": -8.5, "improvement": 1.5,
             "hypothesis": "Score improved by 1.5 kcal/mol. New interactions: [HBond-Asp189]."},
            {"smiles": "c1ccccc1N", "name": "analog_2", "parent_score": -7.0,
             "analog_score": -6.5, "improvement": -0.5, "hypothesis": ""},
        ]

    def test_summary_csv(self):
        """Summary CSV should have correct columns and rows."""
        results = self._sample_results()
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "summary.csv"
            write_summary_csv(results, csv_path)
            assert csv_path.exists()
            with open(csv_path) as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            assert len(rows) == 2
            assert "smiles" in rows[0]
            assert "hypothesis" in rows[0]
            assert "improvement" in rows[0]
            assert rows[0]["name"] == "analog_1"

    def test_improved_smi(self):
        """improved.smi should only contain improved compounds."""
        results = self._sample_results()
        with tempfile.TemporaryDirectory() as td:
            smi_path = Path(td) / "improved.smi"
            write_improved_smi(results, smi_path)
            assert smi_path.exists()
            lines = [l.strip() for l in smi_path.read_text().splitlines() if l.strip()]
            assert len(lines) == 1  # only analog_1 is improved
            assert "analog_1" in lines[0]

    def test_html_report_created(self):
        """HTML report should be created with correct structure."""
        results = self._sample_results()
        with tempfile.TemporaryDirectory() as td:
            html_path = Path(td) / "report.html"
            write_html_report(results, html_path)
            assert html_path.exists()
            content = html_path.read_text()
            assert "Lead Optimization Report" in content
            assert "analog_1" in content
            assert "analog_2" in content
            assert "Parent Score" in content
            assert "Analog Score" in content
            assert "Hypothesis" in content
            assert "<table" in content

    def test_html_report_has_structure_images(self):
        """HTML report should contain SVG structure images."""
        results = self._sample_results()
        with tempfile.TemporaryDirectory() as td:
            html_path = Path(td) / "report.html"
            write_html_report(results, html_path)
            content = html_path.read_text()
            assert "<svg" in content or "svg" in content.lower()

    def test_html_report_color_coded(self):
        """HTML report should color-code improvements."""
        results = self._sample_results()
        with tempfile.TemporaryDirectory() as td:
            html_path = Path(td) / "report.html"
            write_html_report(results, html_path)
            content = html_path.read_text()
            assert "#4ade80" in content  # green for improved
            assert "#f87171" in content  # red for worse

    def test_mol_to_svg(self):
        """mol_to_svg should produce valid SVG."""
        svg = mol_to_svg("c1ccccc1")
        assert svg.startswith("<?xml") or "<svg" in svg

    def test_mol_to_svg_invalid(self):
        """mol_to_svg should handle invalid SMILES gracefully."""
        svg = mol_to_svg("INVALID")
        assert svg == ""
