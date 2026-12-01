"""Web 层测试：把服务器起在后台线程，用真实 HTTP 请求验证每个路由。

为什么单独一个文件：算法层的测试再全，也证明不了"网页能打开、能上传、能下载"。
老师要求的"测试结果"应该覆盖到这一层。
"""

from __future__ import annotations

import base64
import io as _io
import json
import pathlib
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pylight import web  # noqa: E402


class WebServerCase(unittest.TestCase):
    """每个测试类起一个真实服务器，端口由系统分配。"""

    @classmethod
    def setUpClass(cls) -> None:
        web.Handler.uploads = {}
        web.Handler.order = []
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def get(self, path: str):
        with urllib.request.urlopen(self.url(path), timeout=60) as resp:
            return resp.status, resp.headers, resp.read()

    def test_homepage_renders(self):
        status, headers, body = self.get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["Content-Type"])
        text = body.decode("utf-8")
        for token in ("id=\"stage\"", "id=\"target\"", "id=\"dl\"", "把照片拖到这里"):
            self.assertIn(token, text)

    def test_render_returns_jpeg(self):
        status, headers, body = self.get("/render?img=1&target=0.40")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "image/jpeg")
        self.assertEqual(body[:2], b"\xff\xd8")          # JPEG 魔数

    def test_info_endpoint(self):
        status, _, body = self.get("/api/info?img=1")
        data = json.loads(body)
        self.assertEqual(status, 200)
        self.assertIn(data["scene"], ("极暗", "偏暗", "略暗", "正常曝光"))
        self.assertGreater(data["geo"], 0)

    def test_metrics_endpoint_has_histogram(self):
        status, _, body = self.get("/api/metrics?img=1&target=0.40")
        data = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(len(data["hist"]), 24)
        self.assertEqual(sum(data["hist"]), data["hist"] and sum(data["hist"]))
        for key in ("score", "over", "noise", "contrast"):
            self.assertIn(key, data)

    def test_thumbnail(self):
        status, headers, body = self.get("/thumb?img=1")
        self.assertEqual(status, 200)
        self.assertEqual(body[:2], b"\xff\xd8")

    def test_missing_image_returns_404(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get("/render?img=does_not_exist")
        self.assertEqual(ctx.exception.code, 404)

    def test_health(self):
        status, _, body = self.get("/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["status"], "ok")

    def test_upload_then_render_then_download(self):
        # 造一张 400x300 的暗图
        arr = (np.random.default_rng(0).random((300, 400, 3)) * 0.15 * 255).astype(np.uint8)
        buf = _io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        payload = json.dumps(
            {
                "name": "test.png",
                "data": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
            }
        ).encode()

        req = urllib.request.Request(
            self.url("/api/upload"), data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            info = json.loads(resp.read())
        self.assertEqual(info["w"], 400)
        self.assertEqual(info["h"], 300)

        status, headers, body = self.get(f"/render?img={info['id']}&target=0.40")
        self.assertEqual(status, 200)
        self.assertEqual(body[:2], b"\xff\xd8")

        status, headers, body = self.get(f"/download?img={info['id']}&target=0.40")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "image/png")
        self.assertIn("attachment", headers["Content-Disposition"])
        self.assertEqual(body[:8], b"\x89PNG\r\n\x1a\n")   # PNG 魔数

    def _upload_png(self, name="t.png", size=(120, 90)):
        arr = (np.random.default_rng(1).random((*size, 3)) * 0.2 * 255).astype(np.uint8)
        buf = _io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        payload = json.dumps(
            {"name": name,
             "data": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}
        ).encode()
        req = urllib.request.Request(
            self.url("/api/upload"), data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read())["id"]

    def _post_json(self, path, obj):
        req = urllib.request.Request(
            self.url(path), data=json.dumps(obj).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, json.loads(resp.read())

    def test_batch_endpoint(self):
        ids = [self._upload_png(f"b{i}.png") for i in range(2)]
        status, data = self._post_json("/api/batch", {"ids": ids, "target": 0.40})
        self.assertEqual(status, 200)
        self.assertEqual(len(data["items"]), 2)
        self.assertEqual(data["missing"], [])
        for item in data["items"]:
            self.assertTrue(item["image"].startswith("data:image/jpeg;base64,"))
            self.assertIn("score", item)

    def test_batch_skips_missing_id(self):
        """回归：一个失效 id 不能让整批失败（这是网页版报"处理失败"的根因）。"""
        good = self._upload_png("ok.png")
        status, data = self._post_json(
            "/api/batch", {"ids": [good, "uDEADBEEF"], "target": 0.40}
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(data["items"]), 1)
        self.assertEqual(data["missing"], ["uDEADBEEF"])

    def test_batch_all_missing_returns_message(self):
        status, data = self._post_json("/api/batch", {"ids": ["uNOPE"], "target": 0.40})
        self.assertEqual(status, 200)
        self.assertEqual(data["items"], [])
        self.assertTrue(data.get("error"))

    def test_options_endpoint(self):
        status, headers, body = self.get("/api/options?img=1")
        data = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(len(data["options"]), 4)
        self.assertEqual(sum(1 for o in data["options"] if o["recommended"]), 1)
        for o in data["options"]:
            self.assertTrue(o["image"].startswith("data:image/jpeg;base64,"))

    def test_download_all_returns_zip(self):
        ids = [self._upload_png("z1.png"), self._upload_png("z2.png")]
        status, headers, body = self.get(f"/download-all?ids={','.join(ids)}&target=0.40")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "application/zip")
        self.assertEqual(body[:2], b"PK")                 # zip 魔数
        import io as _z
        import zipfile

        with zipfile.ZipFile(_z.BytesIO(body)) as zf:
            self.assertEqual(len(zf.namelist()), 2)

    def test_batch_page_renders(self):
        status, headers, body = self.get("/batch")
        self.assertEqual(status, 200)
        self.assertIn("把多张照片拖到这里", body.decode("utf-8"))

    def test_verify_page_renders(self):
        status, headers, body = self.get("/verify")
        self.assertEqual(status, 200)
        self.assertIn("开始自检", body.decode("utf-8"))

    def test_verify_endpoint_runs_checks(self):
        """网页自检：6 条检查必须全部通过（和命令行测试的核心断言同源）。"""
        status, _, body = self.get("/api/verify")
        data = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(data["total"], 6)
        self.assertTrue(data["ok"], [r for r in data["results"] if not r["ok"]])
        names = {r["name"] for r in data["results"]}
        self.assertIn("复现性基准", names)
        self.assertIn("结果确定性", names)

    def test_assets_served(self):
        status, headers, body = self.get("/assets/mascot.png")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "image/png")
        self.assertEqual(body[:8], b"\x89PNG\r\n\x1a\n")

    def test_upload_rejects_garbage(self):
        payload = json.dumps({"name": "x.png", "data": "data:image/png;base64,bm90YW5pbWFnZQ=="}).encode()
        req = urllib.request.Request(
            self.url("/api/upload"), data=payload,
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=30)
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
