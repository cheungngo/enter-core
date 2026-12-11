import ast
import inspect
import json
import unittest
from pathlib import Path

import jsonschema

import enter_core
from enter_core.claims import REGISTRY
from enter_core.combine import acat
from enter_core.governance import dumps_strict
from enter_core.lint import lint_path
from enter_core.types import ClinicalEvidence, GeneticTier, PValue

PKG_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PKG_ROOT / "src" / "enter_core"


class TestStructuralContracts(unittest.TestCase):
    def test_claims_register_consistency(self) -> None:
        errors = REGISTRY.validate()
        self.assertEqual(errors, [], f"Claims register inconsistencies: {errors}")

    def test_evidence_non_transfer(self) -> None:
        """Structural BAR_INCREMENT=0 check: no public function maps ClinicalEvidence -> GeneticTier."""
        for name in enter_core.__all__:
            obj = getattr(enter_core, name)
            if callable(obj) and not isinstance(obj, type):
                sig = inspect.signature(obj)
                ann_str = str(sig)
                if "ClinicalEvidence" in ann_str:
                    self.assertNotIn("GeneticTier", str(sig.return_annotation))
                    self.assertNotIn("EvidentiaryStatus", str(sig.return_annotation))

    def test_import_layer_contracts(self) -> None:
        """Verify import-linter layer DAG and experimental-as-leaf contract directly via AST."""
        layer_rank = {
            "types": 0,
            "claims": 0,
            "numerics": 1,
            "combine": 2,
            "multitest": 2,
            "meta": 2,
            "coloc": 2,
            "ld": 2,
            "ranking": 2,
            "perturbation": 2,
            "methylation": 2,
            "ontology": 2,
            "experimental": 2,
            "spatial": 3,
            "network": 3,
            "cross_ancestry": 3,
            "governance": 4,
            "lint": 4,
            "cli": 5,
            "testing": 6,
        }
        for py in sorted(SRC_DIR.rglob("*.py")):
            rel = py.relative_to(SRC_DIR)
            if len(rel.parts) < 2:
                continue
            src_pkg = rel.parts[0]
            if src_pkg not in layer_rank:
                continue
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                imported: list[str] = []
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("enter_core."):
                    imported.append(node.module.split(".")[1])
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        if a.name.startswith("enter_core."):
                            imported.append(a.name.split(".")[1])
                for tgt in imported:
                    if tgt == src_pkg or tgt.startswith("_"):
                        continue
                    if tgt == "experimental" and src_pkg != "experimental":
                        self.fail(f"Forbidden import of enter_core.experimental in {rel}")
                    if tgt in layer_rank:
                        self.assertLessEqual(
                            layer_rank[tgt],
                            layer_rank[src_pkg],
                            f"Layer violation: {src_pkg} (L{layer_rank[src_pkg]}) imports {tgt} (L{layer_rank[tgt]}) in {rel}",
                        )

    def test_self_lint_clean(self) -> None:
        vs = lint_path(SRC_DIR)
        self.assertEqual(vs, [], f"enter lint src/ found violations: {vs}")

    def test_json_schema_validation(self) -> None:
        schema_dir = PKG_ROOT / "schemas"
        env_schema = json.loads((schema_dir / "result_envelope_v1.json").read_text(encoding="utf-8"))
        res = acat([PValue.from_z(5.0), PValue.from_p(0.2)])
        payload = json.loads(dumps_strict(res))
        jsonschema.validate(instance=payload, schema=env_schema)


if __name__ == "__main__":
    unittest.main()
