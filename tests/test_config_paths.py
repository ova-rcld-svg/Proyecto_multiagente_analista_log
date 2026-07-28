import unittest
from pathlib import Path

from config import BASE_DIR, DATA_DIR, VECTORSTORE_DIR, EMBEDDING_MODEL


class TestProjectConfig(unittest.TestCase):
    def test_paths_are_project_relative(self):
        self.assertEqual(BASE_DIR, Path(__file__).resolve().parent.parent)
        self.assertEqual(DATA_DIR, BASE_DIR / "data" / "estructura")
        self.assertEqual(VECTORSTORE_DIR, BASE_DIR / "vectorstore" / "db_logistica")

    def test_embedding_model_defaults_to_supported_model(self):
        self.assertEqual(EMBEDDING_MODEL, "gemini-embedding-001")


if __name__ == "__main__":
    unittest.main()
