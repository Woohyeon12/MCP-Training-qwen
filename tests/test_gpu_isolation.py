# 호스트와 컨테이너의 GPU 번호 차이, 단일 워커의 전체 표본 처리, 훈련용 캐시 격리를 회귀 테스트한다.
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import shared
import machine


# 배정된 단일 GPU에서 샘플 누락이나 호스트 캐시 재사용이 일어나지 않는지 확인한다.
class SingleGPU(unittest.TestCase):
    # 학습과 내보내기에서 호스트 그래프가 있더라도 Docker 전용 하위 경로가 선택되는지 검사한다.
    def test_docker_compiles_train_and_export_kernels_in_new_project_caches(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(machine, "ROOT", Path(tmp)):
            with patch.dict(os.environ, {"KTL_RUN_CONTAINER": machine.CFG["docker_container"]}), \
                    patch.object(Path, "is_file", return_value=True):
                for role in ("train", "policy-export"):
                    existing = Path(tmp) / "runtime" / role / "inductor"
                    existing.mkdir(parents=True)
                    (existing / "host-graph").write_text("old kernel path")
                    env = machine.environment(machine.CFG["gpu_uuids"], role)
                    new = Path(env["TORCHINDUCTOR_CACHE_DIR"])
                    self.assertEqual(new, existing / "docker")
                    self.assertEqual(list(new.iterdir()), [])
                    for key in ("TRITON_CACHE_DIR", "UNSLOTH_COMPILE_LOCATION"):
                        self.assertEqual(Path(env[key]).name, "docker")

    # GPU 한 장에서 32문항과 5,000문항 모두 0번 워커에 배정되는지 확인한다.
    def test_one_worker_covers_full_panels(self):
        with patch.dict(shared.CFG, {"gpu_uuids": ["physical-2"]}):
            for size in (32, 5000):
                cases = list(range(size))
                self.assertEqual(shared.worker_rows(cases, 0), cases)
            with self.assertRaises(ValueError):
                shared.worker_rows(cases, 1)

    # 호스트의 2번 카드만 허용할 때 다른 GPU의 UUID를 요청하거나 잘못 노출하면 거부하는지 확인한다.
    def test_physical_gpu_is_identified_by_uuid_inside_container(self):
        with patch.dict(machine.CFG, {"gpu_indices": [2], "gpu_uuids": ["physical-2"]}):
            with patch.object(machine, "gpu_usage", return_value={"physical-2": 4}):
                machine.cuda_idle([2], timeout=0)
            with patch.object(machine, "gpu_usage", return_value={"physical-3": 4}):
                with self.assertRaises(RuntimeError):
                    machine.cuda_idle([2], timeout=0)
            with self.assertRaises(ValueError):
                machine.environment(["physical-3"], "train")
