"""Engine API protocol tests; all requests are mocked, no GPU required."""
import base64
import unittest
from unittest.mock import patch

from runtime.serving.inference_api import SGLangVideoClient, ImageGenerationClient


PNG = b"\x89PNG\r\n\x1a\n" + b"minimal-test-image"
JPEG = b"\xff\xd8\xff" + b"minimal-test-image"
MP4 = b"\x00\x00\x00\x1cftypisom" + b"fake-mp4-contents" * 3


class ImageClientTests(unittest.TestCase):
    def test_optional_auth_headers_forwarded(self):
        headers = {"Modal-Key": "test-key", "Modal-Secret": "test-secret"}
        body = {"data": [{"b64_json": base64.b64encode(PNG).decode()}]}
        with patch("runtime.serving.inference_api.request_json", return_value=body) as call:
            ImageGenerationClient("http://localhost", headers=headers).generate({"prompt": "Test"})
            self.assertEqual(call.call_args.kwargs["headers"], headers)
        video = SGLangVideoClient("http://localhost", headers=headers)
        with patch("runtime.serving.inference_api.request_json", return_value={"id": "job"}) as call:
            video.submit({"prompt": "Test"})
            self.assertEqual(call.call_args.kwargs["headers"], headers)
            video.status("job")
            self.assertEqual(call.call_args.kwargs["headers"], headers)
        with patch("runtime.serving.inference_api.request_bytes", return_value=MP4) as call:
            video.content("job")
            self.assertEqual(call.call_args.kwargs["headers"], headers)

    def test_png_and_jpeg(self):
        client = ImageGenerationClient("http://localhost:8000/")
        for raw, extension in ((PNG, ".png"), (JPEG, ".jpg")):
            body = {"data": [{"b64_json": base64.b64encode(raw).decode()}]}
            with self.subTest(extension=extension), \
                 patch("runtime.serving.inference_api.request_json", return_value=body) as call:
                result = client.generate({"prompt": "Example", "size": "1024x1024"},
                                         timeout=60)
                self.assertEqual(result, (raw, extension))
                call.assert_called_once_with(
                    "http://localhost:8000/v1/images/generations",
                    {"prompt": "Example", "size": "1024x1024"}, timeout=60)

    def test_ming_snapshot_warmup_uses_chat_protocol(self):
        from pathlib import Path
        from runtime.config.model_spec import validate
        from runtime.utils.files import read_json
        from runtime.serving.snapshot_warmup import warm_image_engine
        root = Path(__file__).resolve().parents[1]
        spec = validate(read_json(root / "models/image-003-ming-image-design/model.json"))
        encoded = base64.b64encode(PNG).decode()
        body = {"choices": [{"message": {"content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}
        ]}}]}
        with patch("runtime.utils.http.request_json", return_value=body) as call:
            warm_image_engine(spec, timeout=90)
        self.assertEqual(call.call_args.args[0], "http://127.0.0.1:8000/v1/chat/completions")
        self.assertEqual(call.call_args.args[1]["extra_body"], {
            "width": 2048, "height": 2048, "seed": 0,
            "num_inference_steps": 12, "guidance_scale": 1.0})
        self.assertEqual(call.call_args.kwargs["timeout"], 90)

    def test_invalid_responses_rejected(self):
        client = ImageGenerationClient("http://localhost")
        for body in ({"data": []}, {"data": [{}]},
                     {"data": [{"b64_json": "not valid==="}]},
                     {"data": [{"b64_json": base64.b64encode(b"bad").decode()}]}):
            with self.subTest(body=body), \
                 patch("runtime.serving.inference_api.request_json", return_value=body):
                with self.assertRaises(ValueError):
                    client.generate({"prompt": "Test"})


class VideoClientTests(unittest.TestCase):
    def test_adaptive_polling_backs_off_and_resets_on_state_change(self):
        client = SGLangVideoClient("http://localhost")
        states = [{"status": state} for state in
                  ("queued", "queued", "queued", "queued", "running",
                   "running", "running", "completed")]
        with patch.object(client, "status", side_effect=states), \
             patch("runtime.utils.http.time.sleep") as sleep:
            self.assertEqual(client.wait("job", timeout=30, poll=.5, max_poll=2),
                             {"status": "completed"})
        self.assertEqual([call.args[0] for call in sleep.call_args_list],
                         [.5, 1, 2, 2, .5, 1, 2])

    def test_submit_wait_content_and_generate(self):
        client = SGLangVideoClient("http://localhost:30011/")
        calls = []
        polls = []
        responses = iter(({"status": "queued"}, {"status": "completed"}))

        def fake_json(url, payload=None, **options):
            calls.append((url, payload, options))
            if url.endswith("/v1/videos"):
                return {"id": "job-01"}
            return next(responses)

        with patch("runtime.serving.inference_api.request_json", side_effect=fake_json), \
             patch("runtime.serving.inference_api.request_bytes", return_value=MP4) as content, \
             patch("runtime.utils.http.time.sleep"):
            video_id = client.submit({"prompt": "Rain"}, timeout=300)
            state = client.wait(video_id, timeout=10, poll=1,
                                on_status=lambda item: polls.append(item["status"]))
            self.assertEqual(state["status"], "completed")
            self.assertEqual(polls, ["queued", "completed"])
            self.assertEqual(client.content(video_id, timeout=100), MP4)
            content.assert_called_once_with(
                "http://localhost:30011/v1/videos/job-01/content",
                timeout=100, attempts=2)
        self.assertEqual(video_id, "job-01")
        self.assertEqual(calls[0], ("http://localhost:30011/v1/videos",
                                    {"prompt": "Rain"}, {"timeout": 300}))
        self.assertEqual(calls[1][0], "http://localhost:30011/v1/videos/job-01")

    def test_failed_job_and_invalid_video(self):
        client = SGLangVideoClient("http://localhost")
        with patch("runtime.serving.inference_api.request_json",
                   return_value={"status": "failed", "error": "OOM"}):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                client.wait("job", timeout=10)
        with patch("runtime.serving.inference_api.request_bytes", return_value=b"bad"):
            with self.assertRaisesRegex(ValueError, "Invalid MP4"):
                client.content("job")
        with patch("runtime.serving.inference_api.request_json", return_value={}):
            with self.assertRaisesRegex(ValueError, "no id"):
                client.submit({"prompt": "Test"})

    def test_generate_convenience_and_encoded_job_id(self):
        client = SGLangVideoClient("http://localhost")
        with patch.object(client, "submit", return_value="job"), \
             patch.object(client, "wait") as wait, \
             patch.object(client, "content", return_value=MP4) as content:
            self.assertEqual(client.generate({"prompt": "A"}, timeout=20, poll=1),
                             ("job", MP4))
            wait.assert_called_once_with(
                "job", timeout=20, poll=1, status_timeout=180)
            content.assert_called_once_with("job", timeout=600)
        with patch("runtime.serving.inference_api.request_json",
                   return_value={"status": "completed"}) as fetch:
            client.status("a/b?c")
            self.assertEqual(
                fetch.call_args.args[0],
                "http://localhost/v1/videos/a%2Fb%3Fc")


if __name__ == "__main__":
    unittest.main()
