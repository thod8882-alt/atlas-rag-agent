"""A telemetry reporter cannot deploy a model, follow redirects or run a reservation."""

from contextlib import redirect_stdout
from io import StringIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from atlas_cloud.compute import Heartbeat
from deploy.cloud import heartbeat


class ReporterTests(unittest.TestCase):
    node = "a" * 32
    token = "atlas_node_" + "x" * 43

    def setUp(self):
        self.http = self.enterContext(patch.object(heartbeat.http.client, "HTTPConnection"))
        self.enterContext(
            patch.object(
                heartbeat.shutil, "disk_usage", return_value=SimpleNamespace(total=90 * 10**9, free=10**9)
            )
        )
        self.enterContext(patch.object(heartbeat, "psutil", None))

    def test_local_preview_without_optional_package(self):
        output = StringIO()
        with redirect_stdout(output):
            heartbeat.main([])
        preview = json.loads(output.getvalue())
        self.assertFalse(preview["simulated"])
        self.assertEqual(preview["measurements"]["disk_total_gb"], 90)
        self.assertNotIn("cpu_pct", preview["measurements"])
        self.assertNotIn("gpu_utilization_pct", preview["measurements"])
        Heartbeat.model_validate(preview["measurements"])
        self.http.assert_not_called()

    def test_optional_host_measurements(self):
        sensors = Mock()
        sensors.cpu_percent.return_value = 32.7
        sensors.virtual_memory.return_value = SimpleNamespace(percent=55.4, total=16 * 10**9)
        sensors.boot_time.return_value = 123
        with (
            patch.object(heartbeat, "psutil", sensors),
            patch.object(heartbeat.time, "time", return_value=156),
        ):
            values = Heartbeat.model_validate(heartbeat.sample())
        self.assertEqual(
            (values.cpu_pct, values.ram_pct, values.ram_total_gb, values.uptime_seconds), (32.7, 55.4, 16, 33)
        )
        self.assertIsNone(values.power_w)

    def test_report_is_loopback_only_with_no_model_and_ignores_response_commands(self):
        reply = self.http.return_value.getresponse.return_value
        reply.status = 200
        heartbeat.report(self.node, self.token, 8787)
        self.http.assert_called_once_with("127.0.0.1", 8787, timeout=5)
        request = self.http.return_value.request.call_args
        self.assertEqual(request.args, ("POST", f"/v1/nodes/{self.node}/heartbeat"))
        self.assertEqual(request.kwargs["headers"]["Authorization"], "Bearer " + self.token)
        data = Heartbeat.model_validate_json(request.kwargs["body"])
        self.assertEqual(data.models, [])
        self.assertEqual(data.disk_free_gb, 1)
        reply.read.assert_not_called()
        self.http.return_value.close.assert_called_once()

    def test_invalid_route_or_credentials_and_redirects_fail_closed(self):
        for args in (("../test", self.token, 8787), (self.node, "wrong", 8080), (self.node, self.token, 0)):
            with self.assertRaises(ValueError):
                heartbeat.report(*args)
        self.http.assert_not_called()
        self.http.return_value.getresponse.return_value.status = 302
        with self.assertRaises(RuntimeError) as error:
            heartbeat.report(self.node, self.token, 8080)
        self.assertNotIn(self.token, str(error.exception))
        self.http.assert_called_once()
        self.http.return_value.close.assert_called_once()

    def test_no_token_from_piped_input(self):
        with (
            patch.object(heartbeat.sys.stdin, "isatty", return_value=False),
            patch.object(heartbeat, "getpass") as prompt,
            self.assertRaises(SystemExit),
        ):
            heartbeat.main(["--node-id", self.node])
        prompt.assert_not_called()
        self.http.assert_not_called()
