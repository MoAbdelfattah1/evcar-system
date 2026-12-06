"""Checks of evcar dashboard-map: the shipped map holds the district outlines only, and the map layer is built as the
dashboard was built."""
import json
from pathlib import Path
import re
import tempfile
import unittest

from evcar_recovery import dashboard_map as D

DASHBOARD = Path(__file__).resolve().parents[1] / "evcar_dashboard"


def read_data_file_text(text: str):
    match = re.fullmatch(r'window\.EVCAR_DATA=window\.EVCAR_DATA\|\|\{\};window\.EVCAR_DATA\["([^"]+)"\]=(.*);\n', text, re.S)
    return match.group(1), json.loads(match.group(2))


class ShippedMapTests(unittest.TestCase):
    def test_shipped_map_holds_outlines_only(self):
        name, data = read_data_file_text((DASHBOARD / "data" / "maps.js").read_text(encoding="utf-8"))
        self.assertEqual(name, "maps")
        self.assertEqual(len(data["areas"]), 6)
        self.assertEqual((data["nodes"], data["edges"], data["stations"]), ([], [], []))
        self.assertEqual(data["places"], {"home": {}, "work": {}, "shop": {}})

    def test_reference_holds_checksums_only(self):
        ref = json.loads(D.REFERENCE.read_text(encoding="utf-8"))
        self.assertEqual(set(ref["parts"]), set(D.PARTS))
        self.assertTrue(all(re.fullmatch(r"[0-9a-f]{64}", value) for value in ref["parts"].values()))
        self.assertTrue(all(isinstance(value, int) for value in ref["counts"].values()))


class LayerTests(unittest.TestCase):
    def _network(self, folder: Path) -> None:
        (folder / "district_nodes.csv").write_text("node,district_id,x,y\n1,1,0.0,0.0\n2,1,0.1,0.0\n3,2,0.1,0.2\n")
        (folder / "district_links.csv").write_text("init_node,term_node,district_id\n1,2,1\n2,3,2\n3,9,2\n")
        (folder / "district_stations.csv").write_text("station_id,node,district_id,num_chargers,x,y\n2,3,2,4,0.1,0.2\n1,1,1,10,0.0,0.0\n")
        (folder / "population.csv").write_text("agent_id,home_node,work_node,shop_node\n1,1,2,3\n2,1,,3\n3,2,2,3\n")

    def test_layer_positions_roads_stations_and_places(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)
            self._network(f)
            layer = D.build_layer(f / "district_nodes.csv", f / "district_links.csv", f / "district_stations.csv", f / "population.csv")
        self.assertEqual(layer["nodes"], [[1, -1.5, -3.0], [2, 1.5, -3.0], [3, 1.5, 3.0]])
        self.assertEqual(layer["edges"], [[1, 2], [2, 3]])
        self.assertEqual(layer["stations"], [[-1.5, -3.0], [1.5, 3.0]])
        self.assertEqual(layer["places"], {"home": {"1": 2, "2": 1}, "work": {"2": 2}, "shop": {"3": 3}})
        self.assertEqual(layer["places_max"], {"home": 2, "work": 2, "shop": 3})
        self.assertEqual(read_data_file_text(D.data_file_text(layer)), (D.DATA_NAME, layer))

    def test_a_different_map_is_reported(self):
        ref = json.loads(D.REFERENCE.read_text(encoding="utf-8"))
        layer = {"nodes": [], "edges": [], "stations": [], "places": {}, "places_max": {}}
        self.assertEqual(D.differing_parts(layer, ref), list(D.PARTS))

    def test_a_folder_without_the_dashboard_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                D._dashboard(tmp)


if __name__ == "__main__":
    unittest.main()
