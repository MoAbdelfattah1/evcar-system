"""Identity regression checks for the explicit portable reported-input profile."""
import json
from pathlib import Path
import unittest

import evcar_recovery.reported_results as reported_results


PACKAGE_ROOT = Path(reported_results.__file__).resolve().parent


def selected(profile):
    return {
        path: digest
        for group in ("comparison", "calibration", "actions")
        for role in ("scientific_inputs", "assertion_fixtures")
        for path, digest in profile["groups"][group][role].items()
    }


class ReportedInputProfileTests(unittest.TestCase):
    def test_portable_profile_changes_exactly_three_documented_identities(self):
        original = json.loads((PACKAGE_ROOT / "reported_input_identity.json").read_text())
        portable = json.loads((PACKAGE_ROOT / "reported_input_identity_portable_v1.json").read_text())
        before, after = selected(original), selected(portable)
        self.assertEqual(set(before), set(after))
        changed = {path: (before[path], after[path]) for path in before if before[path] != after[path]}
        self.assertEqual(
            changed,
            {
                "comparison/per_condition_measures.csv": (
                    "4fff5e15c24dbeab28d823444e712168e5c9575559852062b75d1cca793651af",
                    "39c8fddde2bcef701fea46765f276543bf95ecb63e6e1afd3bc3efdb918eb3f7",
                ),
                "expected/actions/flows_c06i_185.csv": (
                    "db8c4930f1efd617359fabca5cef267c06139a23d76445652acf63fcd84533f0",
                    "94914f6e6839d64e3f7094578a6511053a28c59398b5dcff2d4ef9d7be837f70",
                ),
                "expected/calibration/AUTHOR_POLICY_c06.json": (
                    "10df17022b3da3d1632bea4c5e58c545620224558362580ff12ab6cfe4a0a148",
                    "22a12c1790f43a26bbf1f7edec734f483eeaa1a6f36317fc6a1c40543cbbfef8",
                ),
            },
        )

    def test_original_profile_remains_the_default(self):
        self.assertEqual(
            reported_results._profile(Path("/does/not/need/to/exist"), "original")["schema"],
            "evcar_reported_analysis_identity_v1",
        )


if __name__ == "__main__":
    unittest.main()
