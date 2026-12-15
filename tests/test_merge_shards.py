import tempfile
import unittest
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file

from merge_shards import INDEX, merge_in_chunks
from run_artifacts import read_json, write_json


class ShardMergeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        work = Path(temporary.name)
        self.base = work / "base"
        self.adapter = work / "adapter"
        self.merged = work / "merged"
        self.base.mkdir()
        self.adapter.mkdir()

        model = torch.nn.Module()
        model.proj = torch.nn.Linear(3, 4, bias=False, dtype=torch.float16)
        model.other = torch.nn.Linear(2, 2, bias=False, dtype=torch.float16)
        self.original = {name: weight.clone() for name, weight in model.state_dict().items()}
        save_file(self.original, self.base / "one.safetensors")
        write_json(self.base / INDEX, {"weight_map": dict.fromkeys(self.original, "one.safetensors")})
        write_json(self.base / "config.json", {"torch_dtype": "bfloat16"})
        (self.base / "tokenizer.json").write_text("{}", encoding="utf-8")

        settings = LoraConfig(r=2, lora_alpha=3, target_modules=["proj"])
        peft = get_peft_model(model, settings)
        a = torch.tensor([[0.3213, -0.62, 0.47], [0.18, 0.2, 0.093]])
        b = torch.tensor([[0.312, -0.1], [0.35, 0.402], [-0.411, 0.46], [0.05, 0.123]])
        with torch.no_grad():
            peft.base_model.model.proj.lora_A.default.weight.copy_(a)
            peft.base_model.model.proj.lora_B.default.weight.copy_(b)
        peft.save_pretrained(self.adapter)
        self.expected = peft.merge_and_unload().state_dict()

    def test_merges_small_shards_with_the_same_weights_as_peft(self):
        merge_in_chunks(self.base, self.adapter, self.merged, limit=16)
        index = read_json(self.merged / INDEX)["weight_map"]
        self.assertEqual(len(set(index.values())), 2)
        for key, name in index.items():
            self.assertTrue(torch.equal(load_file(self.merged / name)[key], self.expected[key]), key)
        self.assertEqual(read_json(self.merged / "config.json")["torch_dtype"], "float16")
        self.assertTrue((self.merged / "tokenizer.json").is_file())
        self.assertTrue(all(torch.equal(load_file(self.base / "one.safetensors")[k], v) for k, v in self.original.items()))

    def test_failed_merge_leaves_existing_merged_files_in_place(self):
        self.merged.mkdir()
        previous = self.merged / "previous"
        previous.touch()
        adapter = self.adapter / "adapter_model.safetensors"
        save_file({key.replace(".proj.", ".unknown."): tensor for key, tensor in load_file(adapter).items()}, adapter)
        with self.assertRaisesRegex(ValueError, "adapter targets do not match"):
            merge_in_chunks(self.base, self.adapter, self.merged)
        self.assertTrue(previous.is_file())
