import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import app


class TestAppConfig(unittest.TestCase):
    def test_cargar_env_del_proyecto_usa_la_raiz_del_proyecto(self):
        with TemporaryDirectory() as tmp_dir:
            project_dir = Path(tmp_dir)
            (project_dir / ".env").write_text("GROQ_API_KEY=test-key\n", encoding="utf-8")

            original_file = app.__file__
            app.__file__ = str(project_dir / "app.py")
            os.environ.pop("GROQ_API_KEY", None)

            try:
                app.cargar_env_del_proyecto()
                self.assertEqual(os.environ.get("GROQ_API_KEY"), "test-key")
            finally:
                app.__file__ = original_file
                os.environ.pop("GROQ_API_KEY", None)


if __name__ == "__main__":
    unittest.main()
