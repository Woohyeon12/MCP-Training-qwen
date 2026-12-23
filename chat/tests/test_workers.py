"""CPU-only checks for the serving contract. No GPU, SSH or worker startup."""

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from settings import checksum, write

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "remote"))
import grpo_service
import resident


class SelectedAdapter(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_path = Path(tmp.name)
        self.adapter = self.run_path / "grpo"
        self.adapter.mkdir()
        self.weights = self.adapter / "adapter_model.safetensors"
        self.weights.write_bytes(b"test weights")
        self.digest = checksum(self.weights)
        write(self.adapter / "adapter_config.json", {})
        write(
            self.adapter / "receipt.json",
            {
                "weights": self.digest,
                "config": checksum(self.adapter / "adapter_config.json"),
                "parent": "sft",
            },
        )
        self.status = {
            "stage": "complete",
            "decision": {"selected": "grpo", "weights": self.digest, "comparison_cycle": 3},
        }
        write(self.run_path / "status.json", self.status)

    def test_only_final_selection_can_be_loaded(self):
        contract = grpo_service.adapter_contract(self.run_path)
        self.assertEqual(contract["parent_sha256"], self.digest)
        self.assertEqual(contract["cycle"], 3)
        model = Mock()
        with (
            patch.object(grpo_service, "selected_adapter", return_value=contract),
            patch("training.sft.restore_alpha", return_value={"sha256": self.digest}) as restore,
        ):
            self.assertEqual(grpo_service.load_adapter(model), self.digest)
        restore.assert_called_once_with(model, contract)
        model.eval.assert_called_once()
        for field, value in [
            ("stage", "running"),
            ("decision", {"selected": "sft"}),
            ("decision", {"selected": "grpo", "weights": "unexpected"}),
        ]:
            write(self.run_path / "status.json", {**self.status, field: value})
            with self.assertRaises(ValueError):
                grpo_service.adapter_contract(self.run_path)

    def test_modified_checkpoint_is_rejected(self):
        self.weights.write_bytes(b"modified")
        with self.assertRaises(ValueError):
            grpo_service.adapter_contract(self.run_path)

    def test_modified_adapter_configuration_is_rejected(self):
        write(self.adapter / "adapter_config.json", {"r": 8})
        with self.assertRaises(ValueError):
            grpo_service.adapter_contract(self.run_path)


class WorkerSelection(unittest.TestCase):
    def test_model_specific_generation_modes(self):
        locks = {"grpo": resident.Lock()}
        with (
            patch.object(resident, "ACTIVE", ("base", "grpo")),
            patch.dict(resident._locks, locks),
            patch.object(resident, "selected_adapter", return_value={"parent_sha256": "weight-id"}),
            patch.object(resident, "session") as session,
        ):
            proc = session.return_value.__enter__.return_value
            for model, mode in [("base", "router"), ("grpo", "alpha")]:
                resident.generate(model, [1], 3)
                self.assertEqual(session.call_args.args[1:], resident.worker(model))
                proc.generate.assert_called_with([1], 3, mode=mode)
        with self.assertRaises(ValueError):
            resident.worker("unregistered")

    def test_worker_mismatch_stops_before_prompt_is_sent(self):
        stream = io.BytesIO()
        with (
            patch.object(resident, "connection") as connect,
            patch.object(
                resident, "read", return_value=dict(state="ready", adapter="wrong", resident=True)
            ),
        ):
            connect.return_value.__enter__.return_value = (None, stream)
            with self.assertRaises(RuntimeError), resident.session(0, expected="required"):
                self.fail("unverified worker accepted")
            self.assertNotIn(b"prompt", stream.getvalue())
