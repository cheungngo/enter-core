import unittest
import warnings

import numpy as np

import enter_core
from enter_core.cli import main as cli_main
from enter_core.experimental import (
    cat0_excess_contraction,
    glassy_ld_jamming_diagnostic,
    holevo_coloc_capacity_diagnostic,
)
from enter_core.lint import lint_python_source
from enter_core.testing import make_ar1_ld
from enter_core.types import ExperimentalResult, ExperimentalWarning, Result


class TestExperimentalLintCLI(unittest.TestCase):
    def test_experimental_not_in_root_and_warns(self) -> None:
        self.assertFalse(hasattr(enter_core, "glassy_ld_jamming_diagnostic"))
        self.assertFalse(hasattr(enter_core, "cat0_excess_contraction"))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r1 = glassy_ld_jamming_diagnostic(make_ar1_ld(4, 0.5))
            r2 = holevo_coloc_capacity_diagnostic(0.8)
            r3 = cat0_excess_contraction(np.array([1.0, 2.0]), np.array([-1.0, 2.0]))
        self.assertEqual(len(w), 3)
        for item in w:
            self.assertIs(item.category, ExperimentalWarning)
        for r in (r1, r2, r3):
            self.assertIsInstance(r, ExperimentalResult)
            self.assertNotIsInstance(r, Result)

    def test_ast_lint_rules(self) -> None:
        bad_code = """
from numpy import nan_to_num
x = d.get("k", 0)
y = a or 0.0
z = np.where(np.isnan(arr), arr, 0)
s = np.nansum(arr)
df.fill_nan(0)
BAR_INCREMENT = 1
"""
        vs = lint_python_source(bad_code, path="src/enter_core/combine/bad.py")
        rules = {v.rule_id for v in vs}
        self.assertIn("BARE_NAN_TO_NUM_IMPORT", rules)
        self.assertIn("DICT_GET_ZERO", rules)
        self.assertIn("OR_ZERO_FALLBACK", rules)
        self.assertIn("NP_WHERE_ISNAN_ZERO", rules)
        self.assertIn("NP_NAN_AGGREGATION", rules)
        self.assertIn("FILLNA_ZERO", rules)
        self.assertIn("BAR_INCREMENT_MUTATION", rules)

        # Enter-Q experimental import quarantine
        exp_leak = "from enter_core.experimental import glassy_ld_jamming_diagnostic\n"
        vs2 = lint_python_source(exp_leak, path="src/enter_core/coloc/gate.py")
        self.assertTrue(any(v.rule_id == "EXPERIMENTAL_IMPORT_QUARANTINE" for v in vs2))

        # Cell magic %% handled cleanly
        magic = "%%bash\necho hello\n"
        self.assertEqual(lint_python_source(magic), [])

    def test_cli_claims_and_exit_codes(self) -> None:
        self.assertEqual(cli_main(["claims", "validate"]), 0)
        self.assertEqual(cli_main(["lint", "/nonexistent/path/xyz.py"]), 2)


if __name__ == "__main__":
    unittest.main()
