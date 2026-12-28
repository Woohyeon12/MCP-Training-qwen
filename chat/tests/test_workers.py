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
from shared_worker import SharedAdapter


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

    def cycle_checkpoint(self):
        cycle = self.run_path / "cycle-02"
        folder = cycle / "adapter"
        folder.mkdir(parents=True)
        self.weights.rename(folder / self.weights.name)
        write(folder / "adapter_config.json", {"r": 16})
        chosen = dict(cycle=2, accepted=True, weights=self.digest)
        write(cycle / "receipt.json", chosen)
        status = dict(
            stage="complete", cycle=2, cycles=2, champion=cycle.name, compare_cycle=2, accepted=True
        )
        selection = dict(
            cycle=2,
            accepted=True,
            champion=cycle.name,
            grpo=self.digest,
            parent="sft",
            receipts=[dict(cycle=1, accepted=False), chosen],
        )
        write(self.run_path / "status.json", status)
        write(self.run_path / "selection.json", selection)
        return status, selection, folder

    def test_loads_only_the_last_accepted_cycle(self):
        status, selection, folder = self.cycle_checkpoint()
        contract = grpo_service.adapter_contract(self.run_path)
        self.assertEqual(contract["parent_adapter"], str(folder.resolve()))
        self.assertEqual(contract["parent_sha256"], self.digest)
        self.assertEqual(contract["parent_config_sha256"], checksum(folder / "adapter_config.json"))
        self.assertEqual(contract["cycle"], 2)
        status.update(cycle=3, cycles=3, accepted=False)
        selection["receipts"].append(dict(cycle=3, accepted=False))
        write(self.run_path / "status.json", status)
        write(self.run_path / "selection.json", selection)
        self.assertEqual(grpo_service.adapter_contract(self.run_path), contract)

    def test_rejects_conflicting_or_unaccepted_cycle_records(self):
        status, selection, _ = self.cycle_checkpoint()
        for field, value in [
            ("decision", {"selected": "sft"}),
            ("stage", "training"),
            ("compare_cycle", "../other"),
            ("champion", "cycle-01"),
            ("accepted", False),
        ]:
            write(self.run_path / "status.json", {**status, field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                grpo_service.adapter_contract(self.run_path)
        write(self.run_path / "status.json", status)
        for field, value in [("grpo", "changed"), ("receipts", []), ("accepted", False)]:
            write(self.run_path / "selection.json", {**selection, field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                grpo_service.adapter_contract(self.run_path)

    def test_rejects_modified_cycle_weights_and_receipt(self):
        _, _, folder = self.cycle_checkpoint()
        weights = folder / self.weights.name
        weights.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            grpo_service.adapter_contract(self.run_path)
        weights.write_bytes(b"test weights")
        write(folder.parent / "receipt.json", {"cycle": 2, "accepted": True, "weights": "changed"})
        with self.assertRaises(ValueError):
            grpo_service.adapter_contract(self.run_path)


class WorkerSelection(unittest.TestCase):
    def test_shared_mode_is_verified_and_restored(self):
        from contextlib import contextmanager
        from types import SimpleNamespace

        layer = SimpleNamespace(
            lora_A={}, merged=False, disable_adapters=False, active_adapters=["default"]
        )

        @contextmanager
        def disable():
            layer.disable_adapters = True
            try:
                yield
            finally:
                layer.disable_adapters = False

        switch = SharedAdapter(SimpleNamespace(modules=lambda: [layer], disable_adapter=disable))
        with self.assertRaises(TimeoutError), switch.select("router") as enabled:
            self.assertFalse(enabled)
            raise TimeoutError
        with switch.select("alpha") as enabled:
            self.assertTrue(enabled)
        layer.merged = True
        with self.assertRaises(RuntimeError), switch.select("router"):
            self.fail("merged LoRA leaked into the base")

    def test_shared_worker_cannot_return_the_other_model(self):
        proc = resident.Session(Mock(), io.BytesIO(), {"shared": True}, float("inf"))
        with patch.object(resident, "read", return_value={"adapter_enabled": False}):
            with self.assertRaises(RuntimeError):
                proc.generate([1], mode="alpha")
            self.assertFalse(proc.generate([1], mode="router")["adapter_enabled"])

    def test_shared_models_queue_on_one_lock(self):
        if resident.SHARED:
            self.assertIs(resident._locks["grpo"], resident._locks["base"])
        with patch.object(resident, "session") as session:
            proc = session.return_value.__enter__.return_value
            proc.info = {"worker_id": "one", "shared": True}
            proc.generate.return_value = {"inference_ms": 81, "adapter_enabled": False}
            timing = {"gpu_queue_ms": 0, "gpu_inference_ms": 0}
            resident.generate("base", [1], 2, timing)
            resident.generate("base", [1], 2, timing)
            self.assertEqual(timing["gpu_inference_ms"], 162)
            self.assertIs(timing["adapter_enabled"], False)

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
