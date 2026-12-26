"""Le pipeline tourne de bout en bout sur un petit graphe (CPU, sans les données Rome) : le modèle dessine
dans le cadre, et son dessin touche le cadre (fit_to_frame)."""
import sys
from pathlib import Path

import networkx as nx
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import frame_margin, load_graphml  # noqa: E402
from infer import draw  # noqa: E402
from model import LayoutModel  # noqa: E402

SCREENS = [(500, 500), (1920, 1080), (100, 300), (390, 844)]


@pytest.fixture
def grid(tmp_path):
    """Grille 4 x 4, chargée par le vrai chemin de chargement (.graphml)."""
    path = tmp_path / "grille.graphml"
    nx.write_graphml(nx.convert_node_labels_to_integers(nx.grid_2d_graph(4, 4)), path)
    return load_graphml(path)


@pytest.fixture
def model(grid):
    torch.manual_seed(0)
    return LayoutModel(grid.x.shape[1], hidden=16, width=500, height=500).eval()


@pytest.mark.parametrize("width, height", SCREENS)
def test_le_modele_dessine_dans_le_cadre(grid, model, width, height):
    p = draw(model, grid, 3, width, height).positions
    m = frame_margin(width, height)
    assert p.shape == (16, 2) and torch.isfinite(p).all()
    assert (p >= m - 0.01).all() and (p[:, 0] <= width - m + 0.01).all() and (p[:, 1] <= height - m + 0.01).all()


@pytest.mark.parametrize("width, height", SCREENS)
def test_le_dessin_touche_le_cadre(grid, model, width, height):
    p = draw(model, grid, 3, width, height).positions
    m = frame_margin(width, height)
    span = p.max(0).values - p.min(0).values
    centre = (p.max(0).values + p.min(0).values) / 2
    # centré, et agrandi jusqu'à toucher le cadre dans au moins une direction
    assert torch.allclose(centre, torch.tensor([width / 2, height / 2]), atol=0.01)
    assert max(float(span[0]) / (width - 2 * m), float(span[1]) / (height - 2 * m)) == pytest.approx(1, abs=1e-3)
