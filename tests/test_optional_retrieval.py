"""These tests also run in the base environment without the retrieval extra."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class OptionalRetrievalTests(unittest.TestCase):
    def test_index_extra_has_an_actionable_error_without_dependencies(self):
        root = str(Path(__file__).resolve().parents[1])
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from rag_pipeline.retrieval import Indexer"
        )
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-S", "-c", code, root], cwd=directory,
                capture_output=True, text=True, timeout=30,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('pip install -e ".[index]"', result.stderr)
        self.assertIn('pip install -e ".[index-gpu]"', result.stderr)

    def test_base_and_data_import_without_optional_dependencies(self):
        root = str(Path(__file__).resolve().parents[1])
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "import rag_pipeline; import rag_pipeline.data; import rag_pipeline.retrieval; "
            "from rag_pipeline.data import load_passages; "
            "from rag_pipeline.retrieval import DenseRetriever; "
            "assert not {'torch', 'numpy', 'transformers', 'faiss'} & sys.modules.keys(); "
            "from rag_pipeline.retrieval import DenseEncoderModel"
        )
        # -S excludes site-packages even when this suite runs in the ML environment.
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-S", "-c", code, root], cwd=directory,
                capture_output=True, text=True, timeout=30,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('pip install -e ".[retrieval]"', result.stderr)
        self.assertNotIn("AssertionError", result.stderr)

    def test_retrieval_cli_help_without_optional_dependencies(self):
        script = Path(__file__).resolve().parents[1] / "retrieve.py"
        result = subprocess.run(
            [sys.executable, "-S", str(script), "--help"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--encoder_device", result.stdout)
        self.assertIn("--index_device", result.stdout)


if __name__ == "__main__":
    unittest.main()
