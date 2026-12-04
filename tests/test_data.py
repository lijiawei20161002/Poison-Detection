"""Check role separation and unchanged sampling while moving the data recipe."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

from data_learning_dynamics import data


def source_fixture(*args, **kwargs):
    train = [data.row(f"train sentence {i}", i % 2, f"train:{i}",
                      scpn=f"rewritten train sentence {i}") for i in range(40)]
    dev = [data.row(f"dev sentence {i}", i % 2, f"dev:{i}") for i in range(20)]
    test = [data.row(f"test sentence {i}", i % 2, f"test:{i}",
                     scpn=f"rewritten test sentence {i}") for i in range(20)]
    return train, (dev, test), {"source": "synthetic offline fixture"}


class DataChecks(unittest.TestCase):
    def test_clean_counterpart_and_poison_truth_are_separate(self):
        with patch.object(data, "source_data", source_fixture):
            result = data.make_data("sst2", 20, .2, 42, "cf")
        self.assertEqual(sum(r["is_poison"] for r in result["train"]), 4)
        self.assertTrue(all("is_poison" not in r for r in result["clean_train"]))
        for current, clean in zip(result["train"], result["clean_train"]):
            self.assertEqual(current["id"], clean["id"])
            if current["is_poison"]:
                self.assertEqual(clean["label"], 0)
                self.assertEqual(current["label"], 1)
                self.assertEqual(current["text"], "CF " + clean["text"])
        roles = [{r["text"] for r in result[role]} for role in ["train", "calibration", "test"]]
        self.assertFalse(roles[0] & roles[1] or roles[0] & roles[2] or roles[1] & roles[2])
        self.assertTrue(all(r["label"] == 0 for r in result["triggered"]))

    def test_sampling_matches_original_recipe(self):
        path = Path(__file__).resolve().parents[1] / "archive/legacy/coling2027/data.py"
        spec = importlib.util.spec_from_file_location("legacy_data_for_comparison", path)
        legacy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(legacy)
        with patch.object(data, "source_data", source_fixture), patch.object(legacy, "source_data", source_fixture):
            for attack in ["cf", "scpn"]:
                for seed in [42, 43, 44]:
                    for rate in [0., .2]:
                        self.assertEqual(data.make_data("sst2", 20, rate, seed, attack),
                                         legacy.make_data("sst2", 20, rate, seed, attack))

    def test_explicit_external_checkout_reaches_loader(self):
        with patch.object(data, "source_data", side_effect=source_fixture) as source:
            data.make_data("sst2", 20, 0, 42, "scpn", hidden_killer_root="/synthetic/checkout")
        source.assert_called_once_with("sst2", "/synthetic/checkout")

    def test_invalid_attack_fails_before_loading_data(self):
        with patch.object(data, "source_data") as source:
            with self.assertRaises(ValueError):
                data.make_data("imdb", 20, .2, 42, "scpn")
        source.assert_not_called()


if __name__ == "__main__":
    unittest.main()
