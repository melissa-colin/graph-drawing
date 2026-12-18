"""Le pipeline tourne de bout en bout sur un petit graphe (CPU, sans les données Rome) :
le modèle dessine dans le cadre, le décollage enlève une arête posée sur un nœud."""
import sys
from pathlib import Path

import networkx as nx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import Layout, load_graphml  # noqa: E402
from infer import unstick  # noqa: E402
from metrics import edge_node_overlaps  # noqa: E402
from model import LayoutModel  # noqa: E402


def grid(tmp_path):
    """Grille 4 x 4, chargée par le vrai chemin de chargement (.graphml)."""
    path = tmp_path / "grille.graphml"
    nx.write_graphml(nx.convert_node_labels_to_integers(nx.grid_2d_graph(4, 4)), path)
    return load_graphml(path)


def test_le_modele_dessine_dans_le_cadre(tmp_path):
    g = grid(tmp_path)
    torch.manual_seed(0)
    model = LayoutModel(g.x.shape[1], hidden=16, width=500, height=500).eval()
    for width, height in [(500, 500), (1920, 1080), (100, 300)]:
        with torch.no_grad():
            p = model(g, 3, width, height).positions
        assert p.shape == (16, 2) and torch.isfinite(p).all()
        assert (p >= 0).all() and (p[:, 0] <= width).all() and (p[:, 1] <= height).all()


def test_le_decollage_enleve_une_arete_posee_sur_un_noeud(tmp_path):
    g = grid(tmp_path)
    pos = torch.tensor([[50.0 + 100 * c, 50.0 + 100 * r] for r in range(4) for c in range(4)])
    pos[5] = torch.tensor([100.0, 51.0])  # posé sur l'arête 0-1, qui ne le touche pas
    before, after = Layout(pos, 500, 500), unstick(Layout(pos, 500, 500), g)
    assert float(edge_node_overlaps(before, g)) > 1
    assert float(edge_node_overlaps(after, g)) < 0.5  # il ne reste que le bord flou des formes
    assert (after.positions >= 0).all() and (after.positions <= 500).all()
