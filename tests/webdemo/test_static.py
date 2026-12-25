"""Frontend tĩnh: có được phục vụ, và không phụ thuộc CDN."""
from __future__ import annotations

import pathlib
import shutil
import subprocess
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


class TestFrontendSyntax(unittest.TestCase):
    """Dự án không có hạ tầng test JS; đây chỉ là chốt chặn cú pháp."""

    def test_app_js_parses(self):
        node = shutil.which("node") or "/home/admin/miniconda3/bin/node"
        if not pathlib.Path(node).is_file():
            self.skipTest("không có node")
        r = subprocess.run([node, "--check", str(STATIC / "app.js")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_elements_app_js_looks_up_all_exist_in_index_html(self):
        """`$("id")` trỏ vào một id không có trong index.html là lỗi câm."""
        import re

        html = (STATIC / "index.html").read_text(encoding="utf-8")
        js = (STATIC / "app.js").read_text(encoding="utf-8")
        ids_in_html = set(re.findall(r'id="([^"]+)"', html))
        for used in sorted(set(re.findall(r'\$\("([^"]+)"\)', js))):
            with self.subTest(element=used):
                self.assertIn(used, ids_in_html)


if __name__ == "__main__":
    unittest.main()
