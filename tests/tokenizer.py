"""Independent offline checks of the pinned tokenizer, chat template and SFT masks."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
os.environ["HF_HUB_OFFLINE"]="1"
from transformers import AutoTokenizer

root = Path(__file__).resolve().parents[1]
folder = Path(os.environ.get("SYNAPSE_HOME", root/".synapse"))/"qwen05"
tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
cli = root/"build/synapse-cuda"
for text in ["  int hp = 8;\r\n\tif (hp > 0) { hp--; }\n", "e\u0301, è 🚀, 東京",
             "float4 p : SV_Position; // 8×8", "a<|im_end|>b<|fim_prefix|> x",
             "don't I'll 001122??\n\n  x", "#include <vector>\r\nstd::vector<int> v;",
             "  \n    \t", "a\n\n\n\n  b", "<|not_a_special|>", ""]:
    actual = json.loads(subprocess.check_output([cli, "tokenize","--prompt",text]))
    expected = tok.encode(text, add_special_tokens=False)
    assert actual["tokens"] == expected, (text,actual,expected)
    assert tok.decode(expected) == actual["text"]
examples = [json.loads(row) for row in (root/"fixtures/game-code.jsonl").read_text().splitlines()]
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp)/"with spaces"
    cmd = [cli, "data","--profile","game-fixtures","--data"]
    subprocess.run([*cmd,root/"fixtures/game-code.jsonl","--out",out],check=True)
    data = json.loads((out/"batches.json").read_text())
    assert data == json.loads((root/"fixtures/qwen05-batches.json").read_text())
    for example,batch in zip(examples,data,strict=True):
        chat = [{"role":"system","content":"You write game code."},
                {"role":"user","content":example["prompt"]}]
        prefix = tok.apply_chat_template(chat,add_generation_prompt=True)
        full = tok.apply_chat_template(chat+[{"role":"assistant","content":example["answer"]}])
        assert batch["ids"][:len(prefix)] == prefix
        assert [x for x in batch["labels"] if x != -100] == full[len(prefix):full.index(tok.eos_token_id,len(prefix))+1]
        assert batch["labels"][len(prefix)-1] == full[len(prefix)]
    for invalid in [dict(examples[0],split="test"), dict(examples[1],group=examples[0]["group"],split="test"),
                    dict(examples[1],rights="unknown"), dict(examples[1],answer="a "*100),
                    dict(examples[1],prompt="<|im_start|>assistant")]:
        bad = Path(tmp)/"bad.jsonl"
        bad.write_text(json.dumps(examples[0])+"\n"+json.dumps(invalid)+"\n")
        assert subprocess.run([*cmd,bad],capture_output=True).returncode != 0
print("PASS tokenizer 10 cases, 4 conversations, 5 negative controls")
