"""Frontend tĩnh: có được phục vụ, và không phụ thuộc CDN."""
from __future__ import annotations

import pathlib
import unittest

from tests.webdemo.test_api import ApiTestCase

STATIC = pathlib.Path(__file__).resolve().parents[2] / "webdemo" / "static"


class TestStaticAssets(ApiTestCase):
    def test_index_html_is_served_at_root(self):
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_app_js_is_served(self):
        self.assertEqual(self.client.get("/app.js").status_code, 200)

    def test_vendor_cytoscape_is_bundled(self):
        js = STATIC / "vendor" / "cytoscape.min.js"
        self.assertTrue(js.is_file())
        self.assertGreater(js.stat().st_size, 100_000)

    def test_no_remote_assets_are_referenced(self):
        for name in ("index.html", "app.js", "style.css"):
            with self.subTest(file=name):
                text = (STATIC / name).read_text(encoding="utf-8")
                self.assertNotIn("//cdn", text)
                self.assertNotIn("http://", text)
                self.assertNotIn("https://", text)


if __name__ == "__main__":
    unittest.main()
