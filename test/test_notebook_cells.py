import ast
import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    "01_eda.ipynb",
    "02_diagnosis.ipynb",
    "03_model_selection.ipynb",
    "04_model_validation.ipynb",
)
LOCAL_DEFINITION = re.compile(r"^\s*(def|class)\s+\w+", re.MULTILINE)


class NotebookCellTests(unittest.TestCase):
    def test_notebook_cells_have_one_import_facade_and_short_tasks(self):
        for notebook_name in NOTEBOOKS:
            with self.subTest(notebook=notebook_name):
                path = ROOT / "src" / "notebooks" / notebook_name
                notebook = json.loads(path.read_text(encoding="utf-8"))
                code_cells = [
                    "".join(cell["source"])
                    for cell in notebook["cells"]
                    if cell["cell_type"] == "code"
                ]

                self.assertTrue(code_cells)
                self.assertTrue(all(source.strip() for source in code_cells))
                for source in code_cells:
                    code_lines = [
                        line for line in source.splitlines() if line.strip()
                    ]
                    self.assertLessEqual(len(code_lines), 10)
                    self.assertIsNone(LOCAL_DEFINITION.search(source))
                    python_source = "\n".join(
                        line for line in source.splitlines()
                        if not line.lstrip().startswith("%")
                    )
                    syntax_tree = ast.parse(python_source)
                    self.assertFalse(any(
                        isinstance(node, ast.Lambda)
                        for node in ast.walk(syntax_tree)
                    ))

                imports = [
                    line.strip()
                    for source in code_cells
                    for line in source.splitlines()
                    if line.strip().startswith(("from common", "import common"))
                ]
                self.assertEqual(imports, ["import common.ihd_analysis as analysis"])


if __name__ == "__main__":
    unittest.main()
