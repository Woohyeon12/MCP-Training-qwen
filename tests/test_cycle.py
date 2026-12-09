# 임시 폴더와 작은 모의 어댑터만 사용해 세 주기의 승격·정리·재개가 동일한 결과를 내는지 검증한다.
"""Exercise all three cycles and destructive retention using tiny disposable adapters."""
import contextlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import shared
import common
import cycle
import selection
import contrast_data
import locked_panel
from decision_review import revision
from retention import seal_adapter


# 테스트에서 한 필드만 바뀌는 후보 제안을 만들어 실제 편집 도구의 반환 형태를 모사한다.
def proposal(slot,anchor,field,value):
    return {"slot":slot,"field":field,"parameters":dict(anchor,**{field:value}),
            "tool_call":{"field":field,"value":value,"rationale":"test-local"}}


# 여러 주기에 걸친 데이터·파라미터 선택과 삭제 동작을 임시 파일로 검증한다.
class RecursiveExperiment(unittest.TestCase):
    # 5개 파라미터와 대조군 포함 4개 데이터 조건으로 세 주기를 재개해도 최고 어댑터만 남는지 확인한다.
    def test_three_paired_versions_and_single_surviving_checkpoint_after_resume(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            run=Path(tmp).resolve(); home=run/"curriculum"
            stack.enter_context(patch("error_structure.HOME",home))
            stack.enter_context(patch("reviewed_cot.HOME",home))
            stack.enter_context(patch("cot_quota.HOME",home))
            for mod,key,value in [(shared,"RUN",run),(common,"RUN",run),(cycle,"RUN",run),(selection,"RUN",run),
                                  (selection,"HOME",home),(locked_panel,"FOLDER",home/"final-holdout"),
                                  (shared,"HOME",home),(cycle,"HOME",home)]:
                stack.enter_context(patch.object(mod,key,value))
            stack.enter_context(patch.dict(cycle.CFG))
            write=shared.write
            write(run/"identity.json",{"id":"isolated-test"})
            anchor=common.params_file(shared.PROJECT/"config/parameters.py")
            first=[proposal(s,anchor,k,n) for s,k,n in [
                (5,"learning_rate",.00001),(9,"learning_rate",.000015),(10,"learning_rate",.000005),
                (7,"train_examples",1250),(1,"epochs",2)]]
            for e in first: write(run/"round-01/trials"/f"{e['slot']:02d}"/"proposal.json",e)
            observed=[]; bases=[]; prompts=[]

            # 이전 주기 성적이 다음 제안에 전달되는지 점검하며 테스트용 다섯 설정을 돌려준다.
            def propose(folder,hp,history):
                self.assertTrue(history)
                options=cycle.CFG["values"]
                out=[]
                for k,number in [("train_examples",2),("epochs",1),("learning_rate",2)]:
                    for v in [v for v in options[k] if v!=hp[k]][:number]:
                        out.append(proposal(len(out)+1,hp,k,v))
                return out

            # 짧은 모의 가중치와 결정적인 점수로 승패·동률·삭제 경로를 실행한다.
            def fit(n,slot,hp,version):
                observed.append((n,slot,dict(hp),version))
                if version!="original": self.assertTrue((shared.dataset(version)/"data/READY.json").exists())
                folder=run/f"round-{n:02d}/trials/{slot:02d}"
                model=folder/"fit/final_adapter"; model.mkdir(parents=True)
                (model/"adapter_model.safetensors").write_bytes(f"fake-{n}-{slot}".encode())
                write(model/"adapter_config.json",{"base_model_name_or_path":cycle.CFG["base_model"],"r":16,"lora_alpha":32})
                manifest=seal_adapter(model);write(model.parent/"adapter-manifest.json",manifest)
                score={1:1100,2:1000,3:1200}[n]+({30:17,31:40,32:1,33:(48 if n==3 else 40)}.get(slot,slot))
                result={"round":n,"slot":slot,"parameters":hp,"dataset_version":version,"correct":score,"n":1500,
                        "premature":10,"strict_correct":score,"by_group":{},"adapter_sha256":manifest["adapter_model.safetensors"]["sha256"]}
                write(folder/"metrics.json",result)
                return result

            # 리뷰가 해당 주기의 부모 데이터와 우승 파라미터에 연결됐음을 테스트 기록에 남긴다.
            def prepare(n,parent,base,adapter):
                bases.append((n,parent,base["parameters"]))
                self.assertTrue((adapter/"adapter_model.safetensors").is_file())
                write(revision(n)/"review-ready.json",{"actionable":True})
                (revision(n)/"reviews.jsonl.gz").write_bytes(b"test")
                write(shared.workspace(n)/"owner.json",{"cycle":n,"run":"isolated-test"})

            # 개선 데이터의 소유권과 생성 기록을 임시로 구성해 이후 정리 절차를 시험한다.
            def generate(n,parent,version,slot,base):
                prompts.append((n,slot,parent,version))
                root=shared.dataset(version)
                write(root/"owner.json",{"run":"isolated-test","version":version})
                write(root/"data/READY.json",{"splits":{"train":{"source_sha256":version,"tokens_sha256":version,"n":5000}}})
                (revision(n)/(version+"-ledger.jsonl.gz")).write_bytes(b"test ledger")

            def paired(n,path,old,new):
                delta=new["correct"]-old["correct"]
                groups={"all1500":{"n":1500,"net":delta,"early":[0,0],"post_complete_cases":[0,0],"exact_mcnemar_p":.01},
                        "practical500":{"n":500,"net":0}}
                write(revision(n)/(path+".json"),dict(reference=cycle.ref(old),challenger=cycle.ref(new),
                      groups=groups,gate=selection.GATE,qualified=selection.qualifies(groups)))
                return groups
            for module,name,value in [(cycle,"propose_round",propose),(cycle,"fit",fit),(selection,"receipt",paired),
                                      (selection,"previous_regressions",lambda n:None),
                                      (selection,"prepare",prepare),(contrast_data,"generate",generate),
                                      (locked_panel,"score_model",lambda *args:None),(locked_panel,"publish",lambda *args:None),
                                      (cycle,"publish",lambda rows,alphas:None)]:
                stack.enter_context(patch.object(module,name,value))
            cycle.main_loop()
            self.assertEqual(len(observed),27)
            self.assertEqual(len(prompts),12)
            self.assertEqual([v[1] for v in bases],["original","c01-decision-31","c01-decision-31"])
            for n,parent,hp in bases:
                expected=hp if n==1 else common.read(revision(n)/"fit-anchor.json")["parameters"]
                self.assertTrue(all(v[2]==expected for v in observed if v[0]==n and v[1]>=21))
                self.assertEqual({v[2] for v in prompts if v[0]==n},{parent})
            fallback=common.read(revision(2)/"fit-anchor.json")
            self.assertEqual(fallback["fit_anchor"],cycle.ref(common.read(revision(1)/"decision.json")["winner"]))
            self.assertNotEqual(fallback["parameters"],bases[1][2])
            self.assertEqual(common.read(revision(3)/"fit-anchor.json")["mode"],"promoted_parameters")
            best=common.read(home/"champion.json")
            self.assertEqual((best["metrics"]["round"],best["metrics"]["slot"]),(3,33))
            self.assertEqual(list(run.glob("round-*/trials/*/fit/final_adapter/adapter_model.safetensors")),
                             [Path(best["adapter"])/"adapter_model.safetensors"])
            self.assertFalse(any((home/"data").iterdir()))
            self.assertEqual(len(list((home/"receipts").glob("*-data.json"))),12)
            cycle.main_loop()
            self.assertEqual(len(observed),27)
            self.assertEqual(common.read(home/"champion.json"),best)


if __name__=="__main__":unittest.main()
