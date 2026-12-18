"""Cases: a fully measured table of recipes -> yield, with named and anonymised views and an oracle."""
from __future__ import annotations

import csv
import itertools
import os
import string
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

Recipe = tuple[int, ...]  # one level index per variable, in Case.variables order
Allowed = tuple[frozenset[int], ...]  # allowed level indices per variable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Override points to experiments/data, not the raw repository root. No .env loading.
DATA_ROOT = Path(os.environ.get("FORGE_LAB_DATA_ROOT",
    PROJECT_ROOT.parent / "discovery-lab-data/raw/edbo/experiments/data")).expanduser().resolve()
VIEWS = ("named", "anonymised")


@dataclass(frozen=True)
class Variable:
    """One experimental factor. `numeric` is set for ordinal factors (temperature, concentration)."""
    key: str
    label: str
    named: tuple[str, ...]
    anon: tuple[str, ...]
    numeric: tuple[float, ...] | None = None

    def levels(self, view: str) -> tuple[str, ...]:
        return self.named if view == "named" else self.anon


@dataclass
class Case:
    """A case. `yields` is a dense array over the full factorial grid (NaN = not measured in the table)."""
    id: str
    title: str
    variables: tuple[Variable, ...]
    yields: np.ndarray
    blocks: dict[str, list[np.ndarray | None]] = field(default_factory=dict)  # feature kind -> per-variable (levels x d)
    _matrix: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    gp_cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.shape = tuple(len(v.named) for v in self.variables)
        self.grid = np.array(list(itertools.product(*[range(n) for n in self.shape])), dtype=int)
        self.flat = self.yields.reshape(-1)
        self.valid = ~np.isnan(self.flat)
        self.best_yield = float(np.nanmax(self.flat))
        self.best_recipe: Recipe = tuple(int(i) for i in self.grid[int(np.nanargmax(self.flat))])

    @property
    def recipe_count(self) -> int:
        return int(self.valid.sum())

    def facts(self) -> CaseFacts:
        """Metadata-only boundary for strategists; contains no oracle, features or labels."""
        return CaseFacts(self.id, self.title, self.variables, self.recipe_count)

    # ---- oracle -------------------------------------------------------------------------------
    def index(self, recipe: Recipe) -> int:
        return int(np.ravel_multi_index(recipe, self.shape))

    def yield_of(self, recipe: Recipe) -> float:
        """Oracle: the true measured yield of a recipe."""
        y = self.flat[self.index(recipe)]
        if np.isnan(y):
            raise KeyError(f"recipe {recipe} is not in the table")
        return float(y)

    def recipes(self) -> list[Recipe]:
        return [tuple(int(i) for i in self.grid[k]) for k in np.flatnonzero(self.valid)]

    def full_allowed(self) -> Allowed:
        return tuple(frozenset(range(n)) for n in self.shape)

    def candidates(self, measured: set[Recipe] | list[Recipe], allowed: Allowed) -> np.ndarray:
        """Flat indices of unmeasured, in-table recipes whose levels are all allowed."""
        mask = self.valid.copy()
        for j, ok in enumerate(allowed):
            mask &= np.isin(self.grid[:, j], sorted(ok))
        for r in measured:
            mask[self.index(r)] = False
        return np.flatnonzero(mask)

    # ---- views --------------------------------------------------------------------------------
    def level_name(self, var: int, level: int, view: str) -> str:
        return self.variables[var].levels(view)[level]

    def describe(self, recipe: Recipe, view: str) -> str:
        return ", ".join(f"{v.label} {v.levels(view)[i]}" for v, i in zip(self.variables, recipe))

    def recipe_dict(self, recipe: Recipe, view: str) -> dict[str, str]:
        return {v.label: v.levels(view)[i] for v, i in zip(self.variables, recipe)}

    def var_index(self, key: str) -> int:
        return [v.key for v in self.variables].index(key)

    def brief(self, view: str, budget: int) -> str:
        """Short factual brief: no results."""
        lines = [f"Task: find a high-yield recipe for {self.title}. Yield is a percentage (0-100).",
                 f"The search space is every combination of {len(self.variables)} variables ({self.recipe_count} recipes):"]
        for v in self.variables:
            lines.append(f"- {v.label}: {', '.join(v.levels(view))}")
        lines.append(f"You may run at most {budget} experiments, one at a time. Each experiment returns that recipe's measured yield.")
        return "\n".join(lines)

    # ---- features -----------------------------------------------------------------------------
    def matrix(self, kind: str = "onehot") -> np.ndarray:
        """Feature matrix over the full grid (rows aligned with flat indices). kind: onehot | dft."""
        if kind not in self._matrix:
            cols = []
            for j, v in enumerate(self.variables):
                idx = self.grid[:, j]
                if v.numeric is not None:
                    x = np.array(v.numeric, dtype=float)
                    cols.append(((x - x.min()) / (x.max() - x.min()))[idx][:, None])
                elif kind in self.blocks and self.blocks[kind][j] is not None:
                    cols.append(self.blocks[kind][j][idx])
                else:
                    cols.append(np.eye(len(v.named))[idx])
            matrix = np.hstack(cols)
            if kind == "dft-published":
                # Notebook preprocessing: min-max features, then drop correlation > .95.
                span = np.ptp(matrix, axis=0)
                matrix = matrix[:, span > 1e-12]
                matrix = (matrix - matrix.min(0)) / np.ptp(matrix, axis=0)
                corr = np.abs(np.corrcoef(matrix, rowvar=False))
                keep = [j for j in range(matrix.shape[1]) if not np.any(corr[:j, j] > .95)]
                matrix = matrix[:, keep]
            self._matrix[kind] = matrix
        return self._matrix[kind]


@dataclass(frozen=True)
class CaseFacts:
    """Case description copied without a reference to the sealed table."""
    id: str
    title: str
    variables: tuple[Variable, ...]
    recipe_count: int

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(v.named) for v in self.variables)

    level_name = Case.level_name
    describe = Case.describe
    recipe_dict = Case.recipe_dict
    var_index = Case.var_index
    brief = Case.brief


# ---- loading ----------------------------------------------------------------------------------
def _read(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _descriptor_block(path: Path, smiles_levels: list[str], max_components: int = 5, published: bool = False) -> np.ndarray | None:
    """Numeric DFT columns -> standardise -> PCA -> rows scaled to mean squared norm 1 (like one-hot rows)."""
    rows = {}
    for r in _read(path):
        key = next((v for k, v in r.items() if k.lower().endswith("smiles")), None)
        rows[key] = r
    if any(s not in rows for s in smiles_levels):
        return None
    names = list(next(iter(rows.values())).keys())
    cols = []
    for name in names:
        if published and any(term in name for term in ("entry", "vibration", "correlation", "Rydberg",
                "correction", "atom_number", "E-M_angle", "MEAN", "STDEV")):
            continue
        try:
            col = np.array([float(rows[s][name]) for s in smiles_levels])
        except (ValueError, TypeError):
            continue
        if np.all(np.isfinite(col)) and col.std() > 1e-12:
            cols.append((col - col.mean()) / col.std())
    if not cols:
        return None
    x = np.array(cols).T
    if published:
        return x  # Global min-max/correlation pruning happens in matrix().
    u, s, _ = np.linalg.svd(x - x.mean(0), full_matrices=False)
    k = min(max_components, len(smiles_levels) - 1)
    scores = u[:, :k] * s[:k]
    return scores / np.sqrt((scores ** 2).sum(1).mean())


def load_case(name: str = "direct_arylation", root: Path = DATA_ROOT) -> Case:
    """Load a table case. Generic: `*_SMILES` columns are categorical, other columns (not entry/yield) are ordinal.

    Optional readable names come from `<x>-list.csv` files, optional DFT descriptors from `<x>_dft.csv`.
    """
    d = root / name
    rows = _read(d / "experiment_index.csv")
    cols = [c for c in rows[0] if c not in ("entry", "yield")]
    # Fixed variable order for the known case; other cases keep their file order.
    order = ["Ligand_SMILES", "Base_SMILES", "Solvent_SMILES", "Concentration", "Temp_C"]
    cols = [c for c in order if c in cols] + [c for c in cols if c not in order]
    dft_files = {"ligand": "ligand-boltzmann_dft.csv", "base": "base_dft.csv", "solvent": "solvent_dft.csv"}
    variables, level_keys, dft_blocks, published_blocks = [], [], [], []
    for c in cols:
        if c.endswith("_SMILES"):
            stem = c[: -len("_SMILES")]
            key = stem.lower()
            levels = sorted({r[c] for r in rows}, key=lambda s: _first_seen(rows, c, s))
            readable = {}
            lst = d / f"{key}-list.csv"
            if lst.exists():
                readable = {r[c]: r[stem] for r in _read(lst) if stem in r}
            # Level order follows the *-list.csv file when present (stable, documented).
            if readable:
                listed = [s for s in readable if s in levels]
                levels = listed + [s for s in levels if s not in readable]
            named = tuple(readable.get(s, s) for s in levels)
            anon = tuple(string.ascii_uppercase[i] if i < 26 else str(i) for i in range(len(levels)))
            variables.append(Variable(key, stem, named, anon))
            level_keys.append({s: i for i, s in enumerate(levels)})
            dft = d / dft_files.get(key, f"{key}_dft.csv")
            dft_blocks.append(_descriptor_block(dft, levels) if dft.exists() else None)
            published_blocks.append(_descriptor_block(dft, levels, published=True) if dft.exists() else None)
        else:
            vals = sorted({float(r[c]) for r in rows})
            low_mid_high = ("low", "mid", "high") if len(vals) == 3 else tuple(f"level {i + 1}" for i in range(len(vals)))
            unit = {"Temp_C": " °C", "Concentration": " M"}.get(c, "")
            label = {"Temp_C": "Temperature"}.get(c, c)
            named = tuple(f"{v:g}{unit}" for v in vals)
            variables.append(Variable(c.lower(), label, named, low_mid_high, tuple(vals)))
            level_keys.append({v: i for i, v in enumerate(vals)})
            dft_blocks.append(None)
            published_blocks.append(None)
    shape = tuple(len(v.named) for v in variables)
    y = np.full(shape, np.nan)
    for r in rows:
        idx = tuple(lk[(r[c] if c.endswith("_SMILES") else float(r[c]))] for c, lk in zip(cols, level_keys))
        y[idx] = float(r["yield"])
    title = {"direct_arylation": "a palladium-catalysed direct arylation (EDBO benchmark table)"}.get(name, name.replace("_", " "))
    return Case(name, title, tuple(variables), y, blocks={"dft": dft_blocks, "dft-published": published_blocks})


def _first_seen(rows: list[dict[str, str]], col: str, value: str) -> int:
    return next(i for i, r in enumerate(rows) if r[col] == value)
