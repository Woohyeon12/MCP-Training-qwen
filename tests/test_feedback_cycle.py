import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import alpha_review
import feedback100
import feedback_cycle as cycle
import feedback_selector as selector
import three_shot_data
from common import read,write
from curriculum import archive
from qa_panel import stream


def candidate(slot,net,early=0,practical=0,post=0):
    effect={"net":net,"gained":max(0,net),"lost":max(0,-net),"correct":1398+net,"premature":73+early,
            "strict_correct":1390+net,"early_delta":early,"practical_net":practical,"post_delta":post,"by_lesson":{}}
    return {"slot":slot,"model":{"trial":f"/trial/{slot}","sha":str(slot)},"parameters":cycle.settings()[slot],"effect":effect}


class FeedbackCycleTests(unittest.TestCase):
    def test_signed_transitions_keep_direction_peer_and_stop_boundary(self):
        import paired
        import policy_decisions
        import score_replay
        from common import digest
        panel=[{"id":"q"+str(i)} for i in range(1500)]
        prompts={r["id"]:"prompt"+r["id"] for r in panel}
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            stack.enter_context(patch.object(score_replay,"inputs",return_value=(panel,prompts,None,None)))
            stack.enter_context(patch.object(policy_decisions,"regrade",side_effect=lambda case,row,*args:(row,None)))
            stack.enter_context(patch.object(paired,"excess",side_effect=lambda case,row:int(row["id"]=="q2")))
            trial=Path(tmp);record={};refs=[]
            for role,name,wrong in (("baseline_predictions","old",{1,3}),("new_predictions","new",{0,2,3})):
                path=trial/name;area=path/"policy1500";area.mkdir(parents=True);sha="sha-"+name
                rows=[{"id":c["id"],"model":name,"policy_success":i not in wrong,"premature_finish":i==0 and i in wrong,
                       "decisions":[{"prompt_sha256":prompts[c["id"]]}]} for i,c in enumerate(panel)]
                archive(area/"episodes.jsonl.gz",rows);record[role]=digest(area/"episodes.jsonl.gz")
                write(area/"binding.json",{"adapter_sha256":sha,"model":name})
                write(area/"summary.json",{"predictions_sha256":record[role]});refs.append({"trial":str(path),"sha":sha})
            record.update(original_adapter=refs[0]["sha"],new_adapter=refs[1]["sha"])
            dest=trial/"new";write(dest/"comparison.json",record);write(dest/"feedback-effect.json",{"comparison":digest(dest/"comparison.json")})
            prior={"parent":refs[0],"feedback_source":refs[1],"feedback_lost":2,"feedback_gained":1}
            groups,_=selector.signed_changes(prior)
            self.assertEqual([(r["id"],r["boundary"]) for r in groups["regressed"]],[("q0","stopped_with_missing"),("q2","called_after_completion")])
            self.assertEqual([r["id"] for r in groups["recovered"]],["q1"])
            self.assertTrue(all(r["passing_peer"]["policy_success"] and not r["record"]["policy_success"] for group in groups.values() for r in group))
            with self.assertRaises(ValueError):selector.signed_changes({**prior,"feedback_lost":1})

    def test_revised_prompt_drives_training_only_ranking(self):
        from unittest.mock import MagicMock
        import review_patch
        groups={k:[{"id":k+str(i),"review_id":k,"target":{"requirement":"g"}} for i in range(100)] for k in ("a","b")}
        evidence={"counts":{"regressed":8,"recovered":3},"unresolved":{},"by_pattern":{"a":{"regressed":8},"b":{"recovered":3}},
                  "boundaries":{"a":{"regressed":{"stopped_with_missing":8}}}}
        patterns={k:{"reviewed_cases":4,"observed_difference":"준비된 근거와 상세 조회를 연결한다.","shape_group":"deep_serial"}
                  for k in groups}
        rules={"bank":{"selection_evidence":evidence,"patterns":patterns}}
        text="누락된 후속 판단을 우선 고르고 회복한 조건의 성공 예시도 유지한다."
        def step(db,name,system,wire,schema,validate):
            if name=="revise_training_selector":
                self.assertEqual(wire["paired_totals"],evidence["counts"]);ans={"selection_prompt":text}
            else:
                self.assertIn(text,system);self.assertNotIn("id",wire["training_strata"]["a"])
                ans={"a":9,"b":1}
            validate(ans);return {"output":ans,"receipt":{"response_id":name}}
        with tempfile.TemporaryDirectory() as tmp,patch.object(selector,"units_db",return_value=MagicMock()),patch.object(review_patch,"model_step",step):
            auth=Path(tmp);(auth/"transitions").mkdir()
            historical,_=three_shot_data.rank_reserves(groups,{"a":1,"b":1})
            revised,_=three_shot_data.rank_reserves(groups,selector.selection_weights(groups,rules,auth,selector.ORIGINAL))
            self.assertEqual((sum(c["review_id"]=="a" for c in historical[:100]),sum(c["review_id"]=="a" for c in revised[:100])),(50,90))
            self.assertEqual(len({c["id"] for c in revised[:100]}),100)
            self.assertEqual(read(auth/"transitions/selection-prompt.json")["prompt"],text)

    def test_new_paired_failure_is_eligible_only_with_support(self):
        import review_patch
        self.assertFalse(review_patch.supported_pattern({"reviewed_cases":1}))
        self.assertTrue(review_patch.supported_pattern({"reviewed_cases":1,"previous_feedback":{"paired_outcomes":{"regressed":1}}}))
        self.assertFalse(review_patch.supported_pattern({"reviewed_cases":1,"previous_feedback":{"paired_outcomes":{"recovered":2}}}))

    def test_single_variable_trials_and_promotion(self):
        grid=cycle.settings();parent={"trial":"/old","sha":"old"};pilot=grid[2]
        self.assertEqual({tuple(sorted(h.items())) for h in grid.values()}.__len__(),6)
        for slot,hp in list(grid.items())[1:]:
            self.assertEqual(sum(hp[k]!=pilot[k] for k in hp),1,slot)
        for net in (0,-3):
            self.assertEqual(cycle.chosen(parent,[candidate(2,net)])[0],parent)
            with self.assertRaises(ValueError):cycle.chosen(parent,[candidate(2,net),candidate(3,20)])
        trials=[candidate(2,1),candidate(3,27,early=1),candidate(4,30,practical=-1),
                candidate(5,22,post=1),candidate(6,14),candidate(7,15)]
        self.assertEqual(cycle.chosen(parent,trials)[0],trials[-1]["model"])
        trials[-1]=candidate(7,12)
        self.assertEqual(cycle.chosen(parent,trials)[0],parent)

    def test_three_cycles_follow_actual_gate_and_parent_with_new_data(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            base=Path(tmp); ran=[];first={"trial":"/original","sha":"original"}
            stack.enter_context(patch.multiple(cycle,RUN=base,CAMPAIGN=base/"cycles"))
            stack.enter_context(patch.object(cycle,"verify_weights"));stack.enter_context(patch.object(cycle,"retire"))
            for number,delta in enumerate((0,1,-2),1):
                auth=base/f"author-{number}";auth.mkdir()
                write(auth/"review-to-generator.json",{"compiled":{"lesson":{"instruction":{"instruction_delta":"근거를 대조한다."}}}})
                def path(n):return auth/f"edits-{n}.gz"
                for n in (50,100,150):
                    archive(path(n),[{"id":f"{number}/{i}","decision":{"review_id":"lesson"}} for i in range(n)])
                parent=first if number==1 else cycle.previous_decision(number)["winner"]
                def load(trial,hp,received,slot):
                    self.assertEqual(received,parent)
                    c=candidate(slot,delta if slot==2 else 18 if slot==4 else 3)
                    c["model"]={"trial":str(trial),"sha":f"{number}-{slot}"}
                    return c
                with patch.object(cycle,"FEEDBACK_CYCLE",number),patch.object(cycle,"load_candidate",load), \
                        patch.object(three_shot_data,"AUTH",auth),patch.object(three_shot_data,"accepted_path",path), \
                        patch.object(alpha_review,"ensure_source",return_value={"trial":parent["trial"],"adapter_sha256":parent["sha"]}):
                    cycle.run_cycle(lambda slot,hp:ran.append((number,slot)))
                    cycle.run_cycle(lambda *args:self.fail("A completed decision retrained on resume"))
                r=cycle.decision(number)
                self.assertEqual(r["promoted"],number==2)
                self.assertEqual(len(r["used_training_ids"]),[100,250,350][number-1])
                if number==3:self.assertEqual(r["winner"]["sha"],"2-4")
            self.assertEqual([n for n,_ in ran],[1]+[2]*6+[3])

    def test_smaller_cohort_is_a_repeatable_stratified_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def path(n):return root/f"{n}.gz"
            rows=[{"id":f"t{i}","decision":{"review_id":"a" if i<80 else "b"}} for i in range(100)]
            archive(path(100),rows)
            with patch.object(feedback100,"accepted_path",path):
                feedback100.smaller_cohort();small=stream(path(50));feedback100.smaller_cohort()
                self.assertEqual(small,[p for p in rows if p in small])
                self.assertEqual([sum(p["decision"]["review_id"]==key for p in small) for key in ("a","b")],[40,10])

    def test_common_rows_cannot_change_between_sizes(self):
        def bundle(root,ids):
            (root/"data").mkdir(parents=True)
            write(root/"data/train.index.json",[{"id":str(v),"offset":i,"length":1,"feedback_spans":[[0,1]]} for i,v in enumerate(ids)])
            (root/"data/train.i32").write_bytes(b"".join(v.to_bytes(4,"little") for v in ids))
            (root/"train.messages.jsonl").write_text("".join('{"id":"%s"}\n'%v for v in ids))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pilot=root/"pilot";small=root/"small"
            bundle(pilot,[1,2,3]);bundle(small,[1,3])
            with patch.object(feedback100,"DATA",pilot):
                feedback100.verify_nested(small,50)
                (small/"data/train.i32").write_bytes(bytes(8))
                self.assertRaises(ValueError,feedback100.verify_nested,small,50)
