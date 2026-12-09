# 기존 탐색기와 현재 제어기가 공유하는 파라미터 제한, 점수 집계, 학습 표본 추출, 어댑터 정리를 검증한다.
import contextlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import CFG, ROOT, data_digest, digest, params_file, read, trial_dir, write
from data import nested_order
from propose import apply_edit, propose_round
from retention import finalize, owned_path, release_caches, release_view, retire_completed, seal_adapter
from score import judge, summarize
from benchmark1500 import CASE_SHA, GROUPS, PROTOCOL


# 세 그룹의 고정 분모와 후보 소유 정보를 갖춘 테스트용 평가 기록을 만든다.
def panel_result(success):
    groups = {k:{"n":n,"correct":0,"premature":0,"strict_correct":0,"format_error":0,"capped":0} for k,n in GROUPS.items()}
    groups["practical_lookup"].update(correct=success,strict_correct=success)
    return {"metric_protocol":PROTOCOL,"cases_sha256":CASE_SHA,"n":1500,"by_group":groups,
            "correct":success,"strict_correct":success,"premature":0,"format_error":0,"capped":0}


# 임시 경로와 모의 OSS 응답으로 후보 제안·점수·보관 동작을 검증한다.
class SearchTests(unittest.TestCase):
    # 과거 2주기·10후보 설계에서 독립된 한 항목 편집, 이력 전달, 최고 모델 보관을 검사한다.
    def test_two_rounds_ten_independent_edits_and_retention(self):
        """Synthetic small weight files test cleanup, retry and feedback without touching real adapters."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            write(root / "identity.json", {"id":"fixture"})
            history, prompts = [], []
            anchor = params_file(ROOT / "config/parameters.py")
            # 실제 OSS 호출을 대신해 주어진 허용값 중 하나를 고르는 테스트 응답을 만든다.
            def api(_route, payload, **_kw):
                req = json.loads(payload["messages"][1]["content"])
                prompts.append(req)
                field = next(iter(req["allowed_edits"]))
                args = {"field":field, "value":req["allowed_edits"][field][0], "rationale":"fixture"}
                return {"choices":[{"finish_reason":"tool_calls","message":{"tool_calls":[{"function":{
                    "name":"edit_training_parameter", "arguments":json.dumps(args)}}]}}],
                        "id":"fixture","model":"fixture","usage":{}}
            with patch("propose.teacher", lambda _:contextlib.nullcontext()), patch("propose.api", api):
                for rnd in (1, 2):
                    folder = root / f"round-{rnd:02d}"
                    entries = propose_round(folder, anchor, history)
                    self.assertEqual(10, len(entries))
                    self.assertEqual(set(CFG["values"]), {e["field"] for e in entries})
                    measured = []
                    for e in entries:
                        s, params = e["slot"],e["parameters"]
                        self.assertEqual(1, sum(v != anchor[k] for k,v in params.items()))
                        fit = trial_dir(folder,s) / "fit"
                        adapter = fit / "final_adapter"
                        write(fit/"ownership.json", {"experiment":"fixture","round":folder.name,"slot":s,
                                                      "parameters_sha256":data_digest(params)})
                        write(adapter/"adapter_config.json", {"base_model_name_or_path":CFG["base_model"],
                                                              "r":16, "lora_alpha":32})
                        (adapter/"adapter_model.safetensors").write_bytes(f"{rnd}-{s}".encode())
                        manifest = seal_adapter(adapter)
                        write(fit/"adapter-manifest.json", manifest)
                        measured.append({**panel_result(s),"slot":s,"round":rnd,"parameters":params,
                                         "adapter_sha256":manifest["adapter_model.safetensors"]["sha256"]})
                    with self.assertRaises(ValueError):
                        finalize(root,folder,measured[:-1])
                    self.assertEqual(10,len(list(folder.rglob("adapter_model.safetensors"))))
                    if rnd == 1:
                        extra = trial_dir(folder,10) / "fit/final_adapter/unowned.txt"
                        extra.write_text("must survive",encoding="utf-8")
                        with self.assertRaises(ValueError):
                            finalize(root,folder,measured)
                        self.assertTrue(extra.exists())
                        self.assertEqual(10,len(list(folder.rglob("adapter_model.safetensors"))))
                        extra.unlink()
                    alpha = finalize(root, folder, measured)
                    self.assertEqual(10,alpha["slot"])
                    self.assertEqual(alpha,finalize(root,folder,measured))
                    self.assertEqual(1,len(list(folder.rglob("adapter_model.safetensors"))))
                    self.assertEqual(entries,propose_round(folder,anchor,history))
                    anchor = alpha["parameters"]
                    history += measured
                self.assertEqual(20,len(prompts))
                self.assertEqual([],prompts[0]["previous_trials"])
                self.assertEqual(history[:10],prompts[10]["previous_trials"])
                self.assertEqual(history[9]["parameters"],prompts[10]["anchor"])
                self.assertEqual(20,len({data_digest(e["parameters"]) for e in history}))
                self.assertEqual(2,len(list(root.rglob("adapter_model.safetensors"))))

    # 잘린 응답·해석 실패·명시적 종료가 정상 호출 정답으로 집계되는 오류를 막는다.
    def test_metric_only_counts_explicit_complete_decisions(self):
        a,b = {"name":"a","arguments":{"id":"001"}},{"name":"b","arguments":{}}
        self.assertTrue(judge(json.dumps({"tool_calls":[b,a]}),[a,b])["correct"])
        self.assertFalse(judge(json.dumps({"tool_calls":[b]}),[a,b])["correct"])
        self.assertTrue(judge('{"tool_calls":[]}',[a])["premature"])
        self.assertFalse(judge('{"tool_calls":[]}',[],True)["correct"])
        self.assertFalse(judge("finished",[])["correct"])
        self.assertTrue(judge('{"tool_calls":[],"tool_calls":[]}',[])["format_error"])
        with self.assertRaises(ValueError):
            summarize([{"id":"one"}],[])

    # 한 주기의 탈락 가중치를 점진적으로 정리해도 다음 주기 학습과 재검증용 기록이 남는지 본다.
    def test_rolling_loser_cleanup_preserves_the_next_round_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = root / "round-01"
            write(root/"identity.json",{"id":"real-layout-fixture"})
            earlier = root/"unrelated/adapter_model.safetensors"
            earlier.parent.mkdir()
            earlier.write_bytes(b"preserve me")
            measured = []
            for slot, count in enumerate([40,38,50,50,51,49,48,47,46,52],1):
                path = trial_dir(folder,slot)
                fit = path/"fit"
                adapter = fit/"final_adapter"
                hp = {"train_examples":CFG["values"]["train_examples"][slot-1],"epochs":1,"learning_rate":2e-5}
                write(fit/"ownership.json",{"experiment":"real-layout-fixture","round":folder.name,
                                            "slot":slot,"parameters_sha256":data_digest(hp)})
                write(adapter/"adapter_config.json",{"base_model_name_or_path":CFG["base_model"],"r":16,"lora_alpha":32})
                (adapter/"adapter_model.safetensors").write_bytes(str(slot).encode())
                receipt=seal_adapter(adapter)
                write(fit/"adapter-manifest.json",receipt)
                m={**panel_result(count),"round":1,"slot":slot,"parameters":hp,
                   "adapter_sha256":receipt["adapter_model.safetensors"]["sha256"]}
                measured.append(m)
                write(path/"metrics.json",m)
                retire_completed(root,folder)
                if slot<10:
                    self.assertEqual(1,len(list(folder.rglob("adapter_model.safetensors"))))
                    retire_completed(root,folder)
                self.assertEqual(b"preserve me", earlier.read_bytes())
            champion=finalize(root,folder,measured)
            self.assertEqual(10,champion["slot"])
            self.assertEqual(1,len(list(folder.rglob("adapter_model.safetensors"))))
            self.assertEqual(9,len(list(folder.rglob("removal.json"))))
            self.assertEqual(10,len(list(folder.rglob("metrics.json"))))
            self.assertEqual(champion,finalize(root,folder,measured))

    # 허용값 밖의 제안과 파라미터 파일 안의 실행문이 거부되는지 확인한다.
    def test_reject_executable_edits_and_unavailable_values(self):
        anchor = params_file(ROOT / "config/parameters.py")
        with self.assertRaises(ValueError):
            apply_edit(anchor, {"field":"epochs","value":True,"rationale":"x"},{"epochs":[1,2]})
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"parameters.py"
            p.write_text('epochs = open("outside")',encoding="utf-8")
            with self.assertRaises(ValueError):
                params_file(p)

    # 입력 행 순서를 바꿔도 같은 표본 순서가 나오고 작은 표본이 큰 표본에 포함되는지 확인한다.
    def test_data_order_is_nested_and_independent_of_input_order(self):
        rows = [{"id":str(i),"source_count":1+i%4,"parent_mode":"complex","graph_family":str(i%3)}
                for i in range(120)]
        a = nested_order(rows)
        self.assertEqual(a,nested_order(list(reversed(rows))))
        self.assertEqual(120,len(set(a)))
        self.assertTrue(set(a[:50]).issubset(a[:80]))

    # 후보 인덱스와 프로젝트 캐시를 정리할 때 공유 원천 파일과 외부 경로를 보존하는지 확인한다.
    @unittest.skipUnless(os.name=="posix","Linux data references and cache paths")
    def test_view_and_cache_cleanup_preserve_sources_and_external_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp).resolve()
            run = project/"runs/search-01"
            source = project/"source"
            view = run/"data/n-500/data"
            view.mkdir(parents=True)
            (source/"data").mkdir(parents=True)
            links = ("train.i32","val.i32","val.index.json")
            for name in links:
                origin=source/"data"/name
                origin.write_bytes(b"canonical")
                (view/name).symlink_to(origin)
            write(view/"train.index.json",[{"id":"fixture"}])
            write(view/"READY.json",{"splits":{"train":{"index_sha256":digest(view/"train.index.json"),"tokens_sha256":"example"}}})
            with patch.dict(CFG,{"source":str(source)}):
                release_view(run,500)
            self.assertFalse(view.exists())
            self.assertTrue((run/"data/released-views/n-500.json").is_file())
            self.assertTrue(all((source/"data"/name).read_bytes()==b"canonical" for name in links))
            cache=project/"runtime/train/triton"
            cache.mkdir(parents=True)
            (cache/"symlink").symlink_to(source,target_is_directory=True)
            with self.assertRaises(ValueError):
                release_caches(project,run)
            for n in range(1,CFG["rounds"]+1):
                write(run/f"round-{n:02d}/retention.json",{"retained_adapter_count":1})
            release_caches(project,run)
            self.assertFalse(cache.exists())
            self.assertTrue((source/"data/train.i32").is_file())

    # 결과 경로를 심볼릭 링크로 외부에 연결한 경우 소유권 검사가 막는지 확인한다.
    @unittest.skipUnless(os.name=="posix","Linux retention path safety")
    def test_redirected_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp).resolve()
            (base/"run").mkdir()
            (base/"other").mkdir()
            (base/"run"/"fit").symlink_to(base/"other",target_is_directory=True)
            with self.assertRaises(ValueError):
                owned_path(base/"run",base/"run/fit/final_adapter")


if __name__ == "__main__":
    unittest.main()
