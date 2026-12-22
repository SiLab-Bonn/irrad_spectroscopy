import importlib.util
from pathlib import Path

import yaml


def _load_generator():
    path = Path(__file__).resolve().parent.parent / "scripts" / "generate_gamma_table.py"
    spec = importlib.util.spec_from_file_location("generate_gamma_table", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_generator_includes_short_lived_decay_chain_and_filters_others():
    gen = _load_generator()
    html = """<table>
    <tr><td>Energy</td><td>Prob</td><td>Nuclide</td></tr>
    <tr><td>583.187</td><td>85.0</td><td>Tl-208 B- 3.05 M</td></tr>
    <tr><td>238.632</td><td>43.6</td><td>Pb-212 B- 10.64 H</td></tr>
    <tr><td>661.657</td><td>85.1</td><td>Cs-137 B- 30.0 Y</td></tr>
    <tr><td>511.0</td><td>100.0</td><td>O-15 B+ 2.0 M</td></tr>
    </table>"""
    rows = gen.parse_gamma_html(html)
    elem = yaml.safe_load(
        (Path(__file__).resolve().parent.parent / "irrad_spectroscopy" / "tables" / "element_table.yaml").read_text()
    )
    lib = gen.build_library(rows, elem, half_life_min_days=1.0)
    assert "Tl" in lib["isotopes"] and 208 in lib["isotopes"]["Tl"]["A"]
    assert "Pb" in lib["isotopes"] and 212 in lib["isotopes"]["Pb"]["A"]
    assert "Cs" in lib["isotopes"]
    assert "O" not in lib["isotopes"]  # short-lived, not in natural decay chain
    assert lib["isotopes"]["Tl"]["A"][208]["half_life"] > 0


def test_iaea_selection_and_building():
    gen = _load_generator()
    elem = yaml.safe_load(
        (Path(__file__).resolve().parent.parent / "irrad_spectroscopy" / "tables" / "element_table.yaml").read_text()
    )
    ground = [
        {"z": "81", "n": "127", "symbol": "Tl", "half_life_sec": "183.18", "decay_1": "B-"},
        {"z": "8", "n": "7", "symbol": "O", "half_life_sec": "122.24", "decay_1": "B+"},
        {"z": "55", "n": "82", "symbol": "Cs", "half_life_sec": str(30 * 365 * 86400), "decay_1": "B-"},
    ]
    selected = gen.select_iaea_nuclides(ground, half_life_min_days=1.0)
    labels = [f"{n['A']}{n['symbol']}" for n in selected]
    assert "208Tl" in labels
    assert "137Cs" in labels
    assert "15O" not in labels

    rads = {
        "208Tl": [(583.187, 0.845), (2614.511, 0.99754), (100.0, 0.0001)],
        "137Cs": [(661.657, 0.851)],
    }
    lib = gen.build_library_from_iaea(selected, rads, elem)
    assert "Tl" in lib["isotopes"] and 208 in lib["isotopes"]["Tl"]["A"]
    assert "Cs" in lib["isotopes"]
    tl_lines = lib["isotopes"]["Tl"]["A"][208]["lines"]
    assert tl_lines[0] == 2614.511  # sorted by probability
    assert 100.0 not in tl_lines
