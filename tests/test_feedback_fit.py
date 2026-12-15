import json
import tempfile
import unittest
from pathlib import Path

from common import data_digest, digest, write
from feedback100 import PROTOCOL, decision_ranges, json_positions, validate_bundle
from feedback_trainer import action_mask
from feedback_eval import same_batch
from curriculum import archive


class Feedback100Tests(unittest.TestCase):
    def test_exact_nested_field_and_valid_stop(self):
        content=' {"plan":"345", "tool_calls":[{"name":"345","arguments":{"code":"345","term":"a\\"b"}}], "update":{"execute":["r2"]} } '
        p=("tool_calls",0,"arguments","code");q=("tool_calls",0,"arguments","term")
        pos=json_positions(content,{p,q})
        self.assertEqual([json.loads(content[a:b]) for a,b in (pos[p],pos[q])],["345",'a"b'])
        self.assertEqual(pos[p][0],content.index('"345"',content.index('"code"')))
        self.assertRaises(ValueError,json_positions,'{"a":1,"a":2}',{("a",)})
        self.assertRaises(ValueError,json_positions,content,{("tool_calls",1)})
        target={"turn":1,"requirement":"r2"}
        call={"name":"lookup","arguments":{"code":"345"}}
        turns=[{"tool_calls":[call],"update":{"execute":["r2"],"remaining":["r2"]}},
               {"tool_calls":[],"update":{"execute":[],"remaining":[]}}]
        row={"messages":[{"content":json.dumps(t)} for t in turns],"supervised_message_indices":[0,1]}
        contrast={"witness":{"relation":"ready_stop","field":""},"gold":call,"foil":{"stop":True}}
        loc=decision_ranges(row,target,contrast)
        self.assertIn((("tool_calls",0,"name"),"value"),loc[0])
        self.assertEqual(loc[1],[(("tool_calls",),"value")])
        turns[1]["update"]["remaining"]=["r2"];row["messages"][1]["content"]=json.dumps(turns[1])
        self.assertRaises(ValueError,decision_ranges,row,target,contrast)

    def test_mask_never_weights_questions_and_ignores_identical_strings_elsewhere(self):
        self.assertEqual(action_mask({"length":7,"label_spans":[[2,6]],"feedback_spans":[[3,5]]}),[0,0,0,1,1,0,0])
        self.assertRaises(ValueError,action_mask,{"length":7,"label_spans":[[3,5]],"feedback_spans":[[1,3]]})

    def test_order_independent_diagnostic_rejects_truncation_and_missing_calls(self):
        a={"name":"a","arguments":{}};b={"name":"b","arguments":{}}
        self.assertTrue(same_batch([a,b],[b,a],"stop"))
        self.assertFalse(same_batch([a],[a,b],"stop"))
        self.assertFalse(same_batch([a,a,b], [a,b,b], "stop"))
        self.assertFalse(same_batch([a], None, "stop"))
        self.assertFalse(same_batch([],[],"length"))
        self.assertFalse(same_batch(None,[],"stop"))

    def test_compact_training_file_contains_exactly_the_approved_cohort(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            ledger = root / "accepted.jsonl.gz"
            rows = [{"id":str(i), "offset":i*2, "length":2, "feedback_spans":[[1,2]]} for i in range(100)]
            archive(ledger, [{"id":r["id"]} for r in rows])
            index = data / "train.index.json"
            write(index, rows)
            binary = data / "train.i32"
            binary.write_bytes(bytes(100 * 2 * 4))
            messages = root / "train.messages.jsonl"
            messages.write_text("".join(json.dumps({"id":r["id"]})+"\n" for r in rows), encoding="utf8")
            ready = data / "READY.json"
            write(ready, {"splits":{"train":{"n":100, "tokens_sha256":digest(binary),"index_sha256":digest(index)}}})
            write(root / "audit.json", {"protocol":PROTOCOL, "ledger_sha256":digest(ledger),
                  "ids_sha256":data_digest([r["id"] for r in rows]), "messages_sha256":digest(messages),
                  "ready_sha256":digest(ready)})
            self.assertEqual(validate_bundle(root, ledger)["protocol"], PROTOCOL)
            with binary.open("ab") as dst:
                dst.write(bytes(4))
            self.assertRaises(ValueError, validate_bundle, root, ledger)
            binary.write_bytes(bytes(100 * 2 * 4))
            archive(ledger, [{"id":r["id"]} for r in rows[:-1]])
            self.assertRaises(ValueError, validate_bundle, root, ledger)

    def test_peft_restores_trained_parent_values_before_the_first_step(self):
        try:
            import torch
            from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
        except ImportError:
            self.skipTest("PEFT and torch are installed in the training environment")
        from feedback_trainer import restore_alpha
        def fresh():
            cfg = LoraConfig(r=2, lora_alpha=4, lora_dropout=0, target_modules=["layer"])
            return get_peft_model(torch.nn.ModuleDict({"layer":torch.nn.Linear(4,4)}), cfg)
        with tempfile.TemporaryDirectory() as tmp:
            parent, child = fresh(), fresh()
            for param in parent.parameters():
                if param.requires_grad:
                    with torch.no_grad():
                        param.fill_(0.125)
            parent.save_pretrained(tmp, save_embedding_layers=False)
            folder = Path(tmp)
            contract = {"parent_adapter":tmp, "parent_sha256":digest(folder/"adapter_model.safetensors"),
                        "parent_config_sha256":digest(folder/"adapter_config.json")}
            receipt = restore_alpha(child, contract)
            values = get_peft_model_state_dict(child, save_embedding_layers=False)
            self.assertEqual(receipt["tensors_verified"], len(values))
            self.assertTrue(all(torch.all(v==0.125).item() for v in values.values()))
            self.assertRaises(ValueError, restore_alpha, child, {**contract,"parent_sha256":"different"})

    def test_restore_compares_the_layers_selected_by_live_and_persisted_regexes(self):
        try:
            import torch
            from peft import LoraConfig, get_peft_model
        except ImportError:
            self.skipTest("PEFT and torch are installed in the training environment")
        from feedback_trainer import restore_alpha
        def model(pattern):
            base=torch.nn.ModuleDict({key:torch.nn.Linear(2,2) for key in ("proj_a","proj_b","unused")})
            return get_peft_model(base,LoraConfig(r=1,lora_alpha=2,target_modules=pattern))
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);parent=model(r"(?:proj_a|proj_b)")
            parent.save_pretrained(tmp,save_embedding_layers=False)
            contract={"parent_adapter":tmp,"parent_sha256":digest(folder/"adapter_model.safetensors"),
                      "parent_config_sha256":digest(folder/"adapter_config.json")}
            receipt=restore_alpha(model(r"proj_[ab]"),contract)
            self.assertEqual((receipt["target_modules_verified"],receipt["tensors_verified"]),(2,4))
            for selector in (r"proj_a",r"proj_[ab]|unused"):
                with self.subTest(selector=selector), self.assertRaisesRegex(ValueError,"Incompatible alpha target modules"):
                    restore_alpha(model(selector),contract)

    def test_weight_normalization_and_gradient_including_ragged_accumulation(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is available in the training environment")
        from feedback_trainer import causal_loss, token_weight_sum
        from torch.nn import functional as F
        torch.manual_seed(42)
        head=torch.nn.Linear(4,6,bias=False)
        h=torch.randn(1,6,4,requires_grad=True)
        labels=torch.tensor([[-100,1,-100,2,3,1]])
        extra=torch.tensor([[0,1,0,0,0,1]])
        other=torch.tensor([[-100,-100,4,3,1,2]])
        zero=torch.zeros_like(other)
        denom=token_weight_sum({"labels":labels,"feedback_mask":extra})+token_weight_sum({"labels":other,"feedback_mask":zero})
        test=(causal_loss(h,head,labels,extra,denom,2)+causal_loss(h,head,other,zero,denom,3))
        logits=head(h[:,:-1]).reshape(-1,6)
        direct=((F.cross_entropy(logits,labels[0,1:],reduction="none")*(1+extra[0,1:])).sum()+
                F.cross_entropy(logits,other[0,1:],reduction="sum"))/denom
        g=torch.autograd.grad(test,(h,head.weight),retain_graph=True)
        ref=torch.autograd.grad(direct,(h,head.weight))
        self.assertTrue(torch.allclose(test,direct))
        self.assertTrue(all(torch.allclose(x,y,atol=1e-6) for x,y in zip(g,ref)))
