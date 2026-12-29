"""Offline safety regression: deployed HTTP services must require proxy auth."""
import ast
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from runtime.utils.http import modal_proxy_headers

ROOT = Path(__file__).resolve().parents[1]
APPS = ("models/image-001-moss-image", "models/video-001-pika-h3-flex", "models/image-002-minimax-h3-image-sglang")


class PrivateHttpTests(unittest.TestCase):
    def test_media_registration_uses_proxy_auth(self):
        tree = ast.parse((ROOT / "runtime/serving/model_runtime.py").read_text(encoding="utf-8"))
        servers = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Attribute) and node.func.attr == "web_server"]
        # The source-imported method and local registration both require auth.
        self.assertEqual(len(servers), 2)
        for server in servers:
            self.assertTrue(any(k.arg == "requires_proxy_auth" and isinstance(k.value, ast.Constant)
                                and k.value.value is True for k in server.keywords))

    def test_all_http_clients_have_proxy_token_mapping(self):
        services = json.loads((ROOT / "endpoints.example.json").read_text(encoding="utf-8"))["services"]
        for name in ("moss", "pika", "minimax"):
            with self.subTest(service=name):
                self.assertEqual(services[name]["bearer_token_env"], "MODAL_PROXY_TOKEN")
                self.assertNotIn("headers_env", services[name])

    def test_shared_token(self):
        from runtime.serving.inference_api import ImageGenerationClient, SGLangVideoClient
        urls = ["https://test--image.modal.run", "https://test--video.modal.run"]
        env = {"MODAL_PROXY_TOKEN": "wk-id.ws-secret", "MODAL_TRUSTED_ORIGINS": ",".join(urls)}
        with patch.dict(os.environ, env, clear=True):
            for cls, url in zip((ImageGenerationClient, SGLangVideoClient), urls):
                self.assertEqual(cls(url).options, {"headers": {"Authorization": "Bearer wk-id.ws-secret"}})
                self.assertEqual(cls("http://127.0.0.1:8765").options, {})
                with self.assertRaises(ValueError):
                    cls("https://untrusted.modal.run")
                with self.assertRaises(ValueError):
                    cls(url.replace("https:", "http:"))
            os.environ["MODAL_PROXY_TOKEN"] = "bad"
            with self.assertRaises(ValueError):
                ImageGenerationClient(urls[0])

    def test_tela_routes_and_payload(self):
        from runtime.serving.inference_gateway import tela_payload
        from runtime.serving.inference_api import _api_url
        base = "https://test.modal.run?kind=video"
        self.assertEqual(_api_url(base, "/v1/videos/id/content"),
                         "https://test.modal.run/v1/videos/id/content?kind=video")
        body = dict(prompt="test", seed=1, size="864x480")
        self.assertEqual(tela_payload(body, "video")["frames"], 124)
        self.assertEqual(tela_payload(body, "image")["response_format"], "b64_json")
        for extra in (dict(frames=12), dict(source="/local"), dict(size="4x4")):
            with self.assertRaises(ValueError):
                tela_payload(body | extra, "video")

    def test_single_header_on_wire_and_no_redirect(self):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from runtime.utils.http import request_bytes
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append((self.headers.get_all("Authorization"),
                             self.headers.get("Modal-Key"), self.headers.get("Modal-Secret")))
                self.send_response(302 if self.path == "/" else 200)
                self.send_header("Location", "/other")
                self.end_headers()

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with patch.dict(os.environ, {"MODAL_PROXY_TOKEN": "wk-test.ws-test"}, clear=False):
                    with self.assertRaisesRegex(RuntimeError, "302"):
                        request_bytes(f"http://127.0.0.1:{server.server_port}/",
                                      headers=modal_proxy_headers("PIKA"), timeout=3)
                self.assertEqual(seen, [(["Bearer wk-test.ws-test"], None, None)])
            finally:
                server.shutdown()
                thread.join()

    def test_pika_tokens_required(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            modal_proxy_headers("PIKA")
        with patch.dict(os.environ, {"PIKA_MODAL_KEY": "key", "PIKA_MODAL_SECRET": "secret"}, clear=True):
            self.assertEqual(modal_proxy_headers("PIKA"), {
                "Modal-Key": "key", "Modal-Secret": "secret",
            })


if __name__ == "__main__":
    unittest.main()
