import json
from pathlib import Path
import subprocess
import sys


def test_selects_complete_episodes(tmp_path: Path):
    dataset = tmp_path / "data.jsonl"
    rows = []
    for episode, count in (("a", 2), ("b", 3), ("c", 1)):
        for step in range(count):
            rows.append(
                {
                    "id": f"{episode}:{step}",
                    "image": f"{episode}_{step}.png",
                    "mind2web": {"annotation_id": episode},
                }
            )
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "block.json"
    subprocess.run(
        [
            sys.executable,
            "scripts/select_mind2web_episode_block.py",
            "--dataset",
            str(dataset),
            "--minimum-states",
            "4",
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(output.read_text())
    assert payload["selected_episodes"] == 2
    assert payload["selected_states"] == 5
    assert {state["episode_id"] for state in payload["states"]} == {"a", "b"}
