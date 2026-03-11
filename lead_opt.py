#!/usr/bin/env python3
"""Lead optimization pipeline: analog generation + docking + ProLIF interaction hypothesis."""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Draw, FilterCatalog, rdMolDescriptors
from rdkit.Chem import rdFMCS, RWMol
from rdkit.Chem.Draw import rdMolDraw2D

# ---------------------------------------------------------------------------
# R-group library
# ---------------------------------------------------------------------------

RGROUPS = [
    "[F]", "[Cl]", "[Br]", "[OH]", "[OC]", "[N]", "C(F)(F)F", "[C#N]",
    "[CH3]", "[CH2][CH3]", "C(C)C",  # Me, Et, iPr
    "C1CC1",  # cyclopropyl
    "C1COCCN1",  # morpholine (as fragment)
    "C1CCNCC1",  # piperidine
    "C1CNCCN1",  # piperazine
]

# ---------------------------------------------------------------------------
# Bioisostere replacement table
# ---------------------------------------------------------------------------

BIOISOSTERES = {
    "C(=O)O": "c1nnn[nH]1",       # COOH → tetrazole
    "c1ccccc1": "c1ccncc1",       # phenyl → pyridyl
    "[OH]": "[NH2]",              # OH → NH2
    "C(=O)N": "C(=S)N",          # amide → thioamide
    "F": "Cl",                    # F → Cl
    "OC": "SC",                   # OMe → SMe
}

# ---------------------------------------------------------------------------
# Reactive SMARTS to filter out
# ---------------------------------------------------------------------------

REACTIVE_SMARTS = [
    "[N+](=O)[O-]",   # nitro (keep but flag)
    "[SX2]([#6])[#6]",  # skip — thioethers are fine
    "[#6](=O)[Cl,Br,I]",  # acyl halide
    "[#6](=O)O[#6](=O)",  # anhydride
    "C(=O)OO",  # peroxide
    "[N;!R]=[N;!R]",  # diazo
    "[CH2]=[CH][CH]=[CH2]",  # Michael acceptor (linear diene)
]


def _parse_reactive_patterns():
    patterns = []
    for sma in REACTIVE_SMARTS:
        pat = Chem.MolFromSmarts(sma)
        if pat is not None:
            patterns.append(pat)
    return patterns


REACTIVE_PATTERNS = _parse_reactive_patterns()


# ---------------------------------------------------------------------------
# Analog generation strategies
# ---------------------------------------------------------------------------

def _get_attachment_points(mol):
    """Find aromatic/ring carbons with at least one H — good R-group sites."""
    points = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 6 and atom.GetTotalNumHs() > 0:
            points.append(atom.GetIdx())
    return points


def generate_rgroup_analogs(mol):
    """Substitute H atoms on suitable carbons with medicinal chemistry R-groups."""
    analogs = []
    smiles = Chem.MolToSmiles(mol)
    points = _get_attachment_points(mol)

    for idx in points:
        for rg in RGROUPS:
            rg_mol = Chem.MolFromSmiles(rg)
            if rg_mol is None:
                continue
            try:
                emol = Chem.RWMol(mol)
                # Add the R-group atoms
                rg_copy = Chem.RWMol(rg_mol)
                atom_map = {}
                for a in rg_copy.GetAtoms():
                    new_idx = emol.AddAtom(a)
                    atom_map[a.GetIdx()] = new_idx
                for bond in rg_copy.GetBonds():
                    emol.AddBond(
                        atom_map[bond.GetBeginAtomIdx()],
                        atom_map[bond.GetEndAtomIdx()],
                        bond.GetBondType(),
                    )
                # Connect first atom of R-group to attachment point
                first_rg_atom = atom_map[0]
                emol.AddBond(idx, first_rg_atom, Chem.BondType.SINGLE)
                try:
                    Chem.SanitizeMol(emol)
                    new_smi = Chem.MolToSmiles(emol)
                    if new_smi != smiles:
                        analogs.append(new_smi)
                except Exception:
                    pass
            except Exception:
                continue
    return analogs


def generate_bioisostere_analogs(mol):
    """Replace functional groups with bioisosteric equivalents."""
    analogs = []
    smiles = Chem.MolToSmiles(mol)

    for pattern_smi, replacement_smi in BIOISOSTERES.items():
        pattern = Chem.MolFromSmiles(pattern_smi)
        replacement = Chem.MolFromSmiles(replacement_smi)
        if pattern is None or replacement is None:
            continue
        try:
            products = AllChem.ReplaceSubstructs(mol, pattern, replacement)
            for prod in products:
                try:
                    Chem.SanitizeMol(prod)
                    new_smi = Chem.MolToSmiles(prod)
                    if new_smi != smiles:
                        analogs.append(new_smi)
                except Exception:
                    pass
        except Exception:
            continue
    return analogs


def generate_ring_swap_analogs(mol):
    """5↔6 membered ring swaps where applicable."""
    analogs = []
    smiles = Chem.MolToSmiles(mol)
    ring_info = mol.GetRingInfo()

    for ring in ring_info.AtomRings():
        ring_size = len(ring)
        if ring_size == 5:
            # Try expanding to 6-membered by inserting CH2
            try:
                emol = Chem.RWMol(mol)
                # Insert between first two atoms of ring
                a1, a2 = ring[0], ring[1]
                bond = emol.GetBondBetweenAtoms(a1, a2)
                if bond is None:
                    continue
                bt = bond.GetBondType()
                emol.RemoveBond(a1, a2)
                new_idx = emol.AddAtom(Chem.Atom(6))  # carbon
                emol.AddBond(a1, new_idx, bt)
                emol.AddBond(new_idx, a2, Chem.BondType.SINGLE)
                try:
                    Chem.SanitizeMol(emol)
                    new_smi = Chem.MolToSmiles(emol)
                    if new_smi != smiles:
                        analogs.append(new_smi)
                except Exception:
                    pass
            except Exception:
                pass
        elif ring_size == 6:
            # Try contracting to 5-membered by removing one atom (if possible)
            for atom_idx in ring:
                atom = mol.GetAtomWithIdx(atom_idx)
                if atom.GetAtomicNum() == 6 and atom.GetDegree() == 2:
                    try:
                        emol = Chem.RWMol(mol)
                        neighbors = [n.GetIdx() for n in emol.GetAtomWithIdx(atom_idx).GetNeighbors()]
                        if len(neighbors) == 2:
                            emol.RemoveAtom(atom_idx)
                            # Atoms shift after removal
                            n1 = neighbors[0] if neighbors[0] < atom_idx else neighbors[0] - 1
                            n2 = neighbors[1] if neighbors[1] < atom_idx else neighbors[1] - 1
                            if emol.GetBondBetweenAtoms(n1, n2) is None:
                                emol.AddBond(n1, n2, Chem.BondType.SINGLE)
                            Chem.SanitizeMol(emol)
                            new_smi = Chem.MolToSmiles(emol)
                            if new_smi != smiles:
                                analogs.append(new_smi)
                    except Exception:
                        pass
    return analogs


def generate_fragment_growing_analogs(mol):
    """Add small fragments to open valences."""
    fragments = ["C", "CC", "C=O", "CO", "CN", "C(=O)O", "c1ccccc1"]
    analogs = []
    smiles = Chem.MolToSmiles(mol)

    points = _get_attachment_points(mol)
    for idx in points[:10]:  # limit to first 10 attachment points
        for frag_smi in fragments:
            frag = Chem.MolFromSmiles(frag_smi)
            if frag is None:
                continue
            try:
                combo = AllChem.CombineMols(mol, frag)
                emol = Chem.RWMol(combo)
                # Connect first atom of fragment to attachment point
                frag_start = mol.GetNumAtoms()
                emol.AddBond(idx, frag_start, Chem.BondType.SINGLE)
                try:
                    Chem.SanitizeMol(emol)
                    new_smi = Chem.MolToSmiles(emol)
                    if new_smi != smiles:
                        analogs.append(new_smi)
                except Exception:
                    pass
            except Exception:
                continue
    return analogs


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def passes_ro5(mol):
    """Lipinski's Rule of Five."""
    mw = Descriptors.ExactMolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)
    violations = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    return violations <= 1


def has_reactive_groups(mol):
    """Check for reactive/problematic functional groups."""
    for pat in REACTIVE_PATTERNS:
        if mol.HasSubstructMatch(pat):
            return True
    return False


def filter_analogs(smiles_list):
    """Apply Ro5 + no-reactive filter, return valid (smiles, mol) pairs."""
    valid = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        if not passes_ro5(mol):
            continue
        if has_reactive_groups(mol):
            continue
        valid.append((smi, mol))
    return valid


def deduplicate_by_inchikey(smiles_list):
    """Deduplicate SMILES by InChIKey."""
    seen = set()
    unique = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        ik = Chem.inchi.MolToInchi(mol)
        if ik and ik not in seen:
            seen.add(ik)
            unique.append(smi)
    return unique


# ---------------------------------------------------------------------------
# Docking
# ---------------------------------------------------------------------------

def generate_3d_conformer(mol, sdf_path):
    """Generate 3D conformer using ETKDG and write SDF."""
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    result = AllChem.EmbedMolecule(mol_h, params)
    if result == -1:
        # Fallback: use random coords
        AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3())
    AllChem.MMFFOptimizeMolecule(mol_h, maxIters=200)
    writer = Chem.SDWriter(str(sdf_path))
    writer.write(mol_h)
    writer.close()
    return sdf_path


def sdf_to_pdbqt(sdf_path, pdbqt_path):
    """Convert SDF to PDBQT using Meeko."""
    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy
        from meeko import RDKitMolCreate

        supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
        mol = next(supplier)
        if mol is None:
            return False

        preparator = MoleculePreparation()
        mol_setups = preparator.prepare(mol)
        for setup in mol_setups:
            pdbqt_string, is_ok, error_msg = PDBQTWriterLegacy.write_string(setup)
            if is_ok:
                Path(pdbqt_path).write_text(pdbqt_string)
                return True
        return False
    except Exception as e:
        print(f"  Meeko conversion failed: {e}", file=sys.stderr)
        return False


def detect_pocket(protein_pdb, workdir):
    """Run p2rank to detect binding pocket, return (cx, cy, cz) or None."""
    p2rank_out = workdir / "p2rank_out"
    p2rank_out.mkdir(exist_ok=True)
    result = subprocess.run(
        ["prank.sh", "predict", "-f", str(protein_pdb), "-o", str(p2rank_out)],
        capture_output=True, text=True, cwd=str(workdir),
    )
    if result.returncode != 0:
        print(f"p2rank failed: {result.stderr}", file=sys.stderr)
        return None

    # Parse predictions CSV
    csv_files = list(p2rank_out.rglob("*_predictions.csv"))
    if not csv_files:
        return None
    with open(csv_files[0]) as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned = {k.strip(): v.strip() for k, v in row.items()}
            try:
                return (cleaned["center_x"], cleaned["center_y"], cleaned["center_z"])
            except KeyError:
                continue
    return None


def run_unidock(receptor_pdb, ligand_pdbqt, pocket_center, workdir):
    """Run UniDock, return best score or None."""
    cx, cy, cz = pocket_center
    out_dir = workdir / "dock_out"
    out_dir.mkdir(exist_ok=True)
    result = subprocess.run(
        [
            "unidock",
            "--receptor", str(receptor_pdb),
            "--ligand", str(ligand_pdbqt),
            "--center_x", str(cx),
            "--center_y", str(cy),
            "--center_z", str(cz),
            "--size_x", "25",
            "--size_y", "25",
            "--size_z", "25",
            "--dir", str(out_dir),
        ],
        capture_output=True, text=True, cwd=str(workdir),
    )
    best = None
    for line in result.stdout.splitlines():
        m = re.search(r"^\s*\d+\s+([-]?\d+\.?\d*)", line)
        if m:
            val = float(m.group(1))
            if best is None or val < best:
                best = val
    return best


# ---------------------------------------------------------------------------
# ProLIF interaction fingerprint analysis
# ---------------------------------------------------------------------------

def compute_ifp(protein_pdb, ligand_sdf):
    """Compute interaction fingerprint using ProLIF. Returns dict of interactions."""
    try:
        import prolif
        import MDAnalysis as mda

        u_prot = mda.Universe(str(protein_pdb))
        u_lig = mda.Universe(str(ligand_sdf))

        prot = prolif.Molecule.from_mda(u_prot)
        lig = prolif.Molecule.from_mda(u_lig)

        fp = prolif.Fingerprint()
        fp.run_from_iterable([lig], prot)

        interactions = {}
        if len(fp.ifp) > 0:
            frame_data = fp.ifp[0]
            for key, value in frame_data.items():
                if isinstance(key, tuple) and len(key) == 3:
                    lig_res, prot_res, interaction_type = key
                    label = f"{interaction_type}-{prot_res}"
                    interactions[label] = True
        return interactions
    except Exception as e:
        print(f"  ProLIF IFP computation failed: {e}", file=sys.stderr)
        return {}


def diff_ifps(parent_ifp, analog_ifp):
    """Compare two IFPs and return categorized interactions."""
    parent_set = set(parent_ifp.keys())
    analog_set = set(analog_ifp.keys())

    new = sorted(analog_set - parent_set)
    lost = sorted(parent_set - analog_set)
    retained = sorted(parent_set & analog_set)

    return {"new": new, "lost": lost, "retained": retained}


def generate_hypothesis(improvement, ifp_diff):
    """Generate a human-readable interaction hypothesis string."""
    parts = [f"Score improved by {abs(improvement):.1f} kcal/mol."]

    if ifp_diff["new"]:
        new_str = ", ".join(ifp_diff["new"])
        parts.append(f"New interactions: [{new_str}].")
    if ifp_diff["lost"]:
        lost_str = ", ".join(ifp_diff["lost"])
        parts.append(f"Lost: [{lost_str}].")
    if ifp_diff["retained"]:
        parts.append(f"Retained {len(ifp_diff['retained'])} interactions.")

    return " ".join(parts)


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def mol_to_svg(smiles, width=250, height=200):
    """Render SMILES as inline SVG for HTML report."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def write_summary_csv(results, output_path):
    """Write summary.csv with all results."""
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["smiles", "name", "parent_score", "analog_score", "improvement", "hypothesis"])
        for r in results:
            writer.writerow([
                r["smiles"], r["name"], r["parent_score"],
                r.get("analog_score", ""), r.get("improvement", ""),
                r.get("hypothesis", ""),
            ])


def write_improved_smi(results, output_path):
    """Write SMILES of improved compounds."""
    with open(output_path, "w") as f:
        for r in results:
            if r.get("improvement") and r["improvement"] > 0:
                f.write(f"{r['smiles']} {r['name']}\n")


def write_html_report(results, output_path):
    """Write an HTML report with sortable table and 2D structure images."""
    rows_html = []
    for r in results:
        svg = mol_to_svg(r["smiles"])
        imp = r.get("improvement")
        if imp is not None and imp > 0:
            color = "#4ade80"  # green
        elif imp is not None and imp < 0:
            color = "#f87171"  # red
        else:
            color = "#e1e4ed"  # neutral

        imp_str = f"{imp:.2f}" if imp is not None else "N/A"
        hyp = r.get("hypothesis", "")

        rows_html.append(f"""
        <tr>
            <td>{r['name']}</td>
            <td class="structure">{svg}</td>
            <td>{r['smiles']}</td>
            <td>{r.get('parent_score', 'N/A')}</td>
            <td>{r.get('analog_score', 'N/A')}</td>
            <td style="color: {color}; font-weight: 600;">{imp_str}</td>
            <td>{hyp}</td>
        </tr>""")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Lead Optimization Report</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #0f1117; color: #e1e4ed; margin: 2rem; }}
  h1 {{ font-size: 1.5rem; margin-bottom: 1rem; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  th, td {{ text-align: left; padding: 0.5rem 0.75rem; border-bottom: 1px solid #2a2d3a; }}
  th {{ color: #8b8fa3; font-weight: 600; font-size: 0.75rem; text-transform: uppercase;
       cursor: pointer; user-select: none; }}
  th:hover {{ color: #6c8cff; }}
  tr:hover td {{ background: rgba(108,140,255,0.05); }}
  .structure svg {{ max-width: 250px; max-height: 200px; }}
  .summary {{ margin-bottom: 1.5rem; color: #8b8fa3; }}
</style>
</head>
<body>
<h1>Lead Optimization Report</h1>
<p class="summary">Total analogs: {len(results)} | Improved: {sum(1 for r in results if r.get('improvement') and r['improvement'] > 0)}</p>
<table id="report-table">
<thead>
<tr>
  <th onclick="sortTable(0)">Name</th>
  <th>Structure</th>
  <th onclick="sortTable(2)">SMILES</th>
  <th onclick="sortTable(3)">Parent Score</th>
  <th onclick="sortTable(4)">Analog Score</th>
  <th onclick="sortTable(5)">&Delta;Score</th>
  <th>Hypothesis</th>
</tr>
</thead>
<tbody>
{"".join(rows_html)}
</tbody>
</table>
<script>
let sortDir = {{}};
function sortTable(col) {{
  const table = document.getElementById('report-table');
  const tbody = table.tBodies[0];
  const rows = Array.from(tbody.rows);
  sortDir[col] = !sortDir[col];
  rows.sort((a, b) => {{
    let va = a.cells[col].textContent.trim();
    let vb = b.cells[col].textContent.trim();
    let na = parseFloat(va), nb = parseFloat(vb);
    if (!isNaN(na) && !isNaN(nb)) return sortDir[col] ? na - nb : nb - na;
    return sortDir[col] ? va.localeCompare(vb) : vb.localeCompare(va);
  }});
  rows.forEach(r => tbody.appendChild(r));
}}
</script>
</body>
</html>"""

    Path(output_path).write_text(html)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(hit_smiles, protein_pdb, generations, analogs_per_gen, output_dir,
                 strategies=None, threshold=0.3, progress_callback=None):
    """Run the full lead optimization pipeline.

    Args:
        hit_smiles: SMILES string of the hit compound
        protein_pdb: Path to protein PDB file
        generations: Number of optimization generations
        analogs_per_gen: Target number of analogs per generation
        output_dir: Output directory path
        strategies: List of strategies to use (default: all)
        threshold: Score improvement threshold for hypothesis generation
        progress_callback: Optional callable(message) for progress updates
    """
    if strategies is None:
        strategies = ["rgroup", "bioisostere", "ring_swap", "fragment"]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    poses_dir = output_dir / "poses"
    poses_dir.mkdir(exist_ok=True)

    def log(msg):
        print(msg)
        if progress_callback:
            progress_callback(msg)

    hit_mol = Chem.MolFromSmiles(hit_smiles)
    if hit_mol is None:
        log(f"ERROR: Invalid hit SMILES: {hit_smiles}")
        return []

    protein_pdb = Path(protein_pdb)
    workdir = Path(tempfile.mkdtemp(prefix="leadopt_"))

    # Detect pocket
    log("=== Detecting binding pocket with p2rank ===")
    pocket = detect_pocket(protein_pdb, workdir)
    if pocket is None:
        log("ERROR: Could not detect binding pocket")
        return []
    log(f"Pocket center: ({pocket[0]}, {pocket[1]}, {pocket[2]})")

    # Dock parent hit
    log("=== Docking parent hit ===")
    parent_sdf = workdir / "parent.sdf"
    generate_3d_conformer(hit_mol, parent_sdf)
    parent_pdbqt = workdir / "parent.pdbqt"
    if not sdf_to_pdbqt(parent_sdf, parent_pdbqt):
        log("ERROR: Could not convert parent hit to PDBQT")
        return []
    parent_score = run_unidock(protein_pdb, parent_pdbqt, pocket, workdir)
    if parent_score is None:
        log("ERROR: Could not dock parent hit")
        return []
    log(f"Parent hit score: {parent_score:.2f} kcal/mol")

    # Compute parent IFP
    log("=== Computing parent interaction fingerprint ===")
    parent_ifp = compute_ifp(protein_pdb, parent_sdf)
    log(f"Parent interactions: {len(parent_ifp)}")

    all_results = []
    current_hits = [hit_smiles]

    for gen in range(generations):
        log(f"\n=== Generation {gen + 1}/{generations} ===")

        # Step 1: Generate analogs
        log("Generating analogs...")
        all_analogs = []
        for seed_smi in current_hits:
            seed_mol = Chem.MolFromSmiles(seed_smi)
            if seed_mol is None:
                continue

            if "rgroup" in strategies:
                all_analogs.extend(generate_rgroup_analogs(seed_mol))
            if "bioisostere" in strategies:
                all_analogs.extend(generate_bioisostere_analogs(seed_mol))
            if "ring_swap" in strategies:
                all_analogs.extend(generate_ring_swap_analogs(seed_mol))
            if "fragment" in strategies:
                all_analogs.extend(generate_fragment_growing_analogs(seed_mol))

        log(f"  Raw analogs: {len(all_analogs)}")

        # Deduplicate
        all_analogs = deduplicate_by_inchikey(all_analogs)
        log(f"  After dedup: {len(all_analogs)}")

        # Cap before filtering
        cap = analogs_per_gen * 3
        if len(all_analogs) > cap:
            all_analogs = all_analogs[:cap]
            log(f"  Capped at: {cap}")

        # Filter
        valid = filter_analogs(all_analogs)
        log(f"  After Ro5 + reactive filter: {len(valid)}")

        # Take top N
        if len(valid) > analogs_per_gen:
            valid = valid[:analogs_per_gen]

        # Step 2: Dock all analogs
        log(f"Docking {len(valid)} analogs...")
        gen_results = []
        for i, (smi, mol) in enumerate(valid):
            name = f"gen{gen + 1}_analog_{i + 1}"
            log(f"  [{i + 1}/{len(valid)}] Docking {name}...")

            lig_dir = workdir / f"gen{gen + 1}" / f"lig_{i}"
            lig_dir.mkdir(parents=True, exist_ok=True)

            sdf_path = lig_dir / "ligand.sdf"
            generate_3d_conformer(mol, sdf_path)
            pdbqt_path = lig_dir / "ligand.pdbqt"

            if not sdf_to_pdbqt(sdf_path, pdbqt_path):
                log(f"    Skipping {name}: PDBQT conversion failed")
                continue

            score = run_unidock(protein_pdb, pdbqt_path, pocket, lig_dir)
            if score is None:
                log(f"    Skipping {name}: docking failed")
                continue

            improvement = parent_score - score  # positive = better
            log(f"    Score: {score:.2f} (improvement: {improvement:+.2f})")

            result = {
                "smiles": smi,
                "name": name,
                "parent_score": parent_score,
                "analog_score": score,
                "improvement": improvement,
                "hypothesis": "",
            }

            # Step 4: IFP analysis for improved analogs
            if improvement > threshold:
                log(f"    Computing interaction hypothesis...")
                analog_ifp = compute_ifp(protein_pdb, sdf_path)
                ifp_diff = diff_ifps(parent_ifp, analog_ifp)
                result["hypothesis"] = generate_hypothesis(improvement, ifp_diff)
                log(f"    {result['hypothesis']}")

                # Save pose
                shutil.copy2(sdf_path, poses_dir / f"{name}.sdf")

            gen_results.append(result)

        all_results.extend(gen_results)

        # Use improved analogs as seeds for next generation
        improved = [r["smiles"] for r in gen_results if r["improvement"] > 0]
        if improved:
            current_hits = improved[:10]  # top 10 improved as seeds
        log(f"  Generation {gen + 1} complete: {len(gen_results)} docked, {len(improved)} improved")

    # Step 5: Output
    log("\n=== Writing output ===")

    # Sort by improvement
    all_results.sort(key=lambda r: r.get("improvement", 0), reverse=True)

    write_summary_csv(all_results, output_dir / "summary.csv")
    log(f"  summary.csv: {len(all_results)} compounds")

    write_improved_smi(all_results, output_dir / "improved.smi")
    n_improved = sum(1 for r in all_results if r.get("improvement") and r["improvement"] > 0)
    log(f"  improved.smi: {n_improved} compounds")

    write_html_report(all_results, output_dir / "report.html")
    log(f"  report.html generated")

    log(f"\nPipeline complete. Results in {output_dir}")

    # Cleanup
    shutil.rmtree(workdir, ignore_errors=True)

    return all_results


def main():
    parser = argparse.ArgumentParser(description="Lead Optimization Pipeline")
    parser.add_argument("--hit", required=True, help="Hit SMILES string")
    parser.add_argument("--protein", required=True, help="Protein PDB file")
    parser.add_argument("--generations", type=int, default=2, help="Number of optimization generations")
    parser.add_argument("--analogs-per-gen", type=int, default=50, help="Target analogs per generation")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--strategies", nargs="+",
                        choices=["rgroup", "bioisostere", "ring_swap", "fragment"],
                        default=None, help="Analog generation strategies")
    parser.add_argument("--threshold", type=float, default=0.3,
                        help="Score improvement threshold for hypothesis (kcal/mol)")
    args = parser.parse_args()

    run_pipeline(
        hit_smiles=args.hit,
        protein_pdb=args.protein,
        generations=args.generations,
        analogs_per_gen=args.analogs_per_gen,
        output_dir=args.output,
        strategies=args.strategies,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
