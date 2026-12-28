"""Measures prompt length on real mid-episode histories (tuning seeds). Tokens are estimated at 3.3 characters each."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dtom.llm.client import MockClient  # noqa: E402
from dtom.runner import load, run_alloc, run_cage  # noqa: E402

if __name__ == "__main__":
    out, ex = {}, {}
    for env, at, B, s in (("cage", "official", 5, 1004), ("alloc", "L2", 1, 5004)):
        out[env] = {}
        for kind, m in (("belief", "llmA"), ("direct", "direct")):
            c = MockClient("ok")
            inp, ans, orig = [], [], c.chat

            def chat(msgs):
                r = orig(msgs)
                inp.append(sum(len(x["content"]) for x in msgs))
                ans.append(len(r["text"]))
                if len(inp) == 8:
                    ex[f"{env}-{kind}"] = msgs
                return r
            c.chat = chat
            (run_cage if env == "cage" else run_alloc)(dict(env=env, attacker=at, method=m, budget=B, noise=[0, 0], response="full", seed=s), load("protocol.yaml"), c)
            out[env][kind] = dict(prompt_tokens=round(sum(inp) / len(inp) / 3.3), answer_tokens=round(sum(ans) / len(ans) / 2.2))
    (ROOT / "docs/prompt_sizes.json").write_text(json.dumps(out, indent=1))
    (ROOT / "docs/example_prompts.md").write_text("# Example prompts (epoch 8 of a tuning episode)\n\n" + "\n\n".join(
        f"## {k}\n\n### System\n\n```\n{m[0]['content']}\n```\n\n### User\n\n```\n{m[1]['content']}\n```" for k, m in ex.items()) + "\n", encoding="utf-8")
    print(out)
