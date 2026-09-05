import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_vera_ui_graph_features import parse_accessibility_tree


def test_accessibility_parser_reads_first_json_object_without_fixed_suffix():
    record = {
        "conversations": [
            {
                "value": (
                    "Task: test\n\nAccessibility tree: {\"button\": \"(10, 20)\"}\n\n"
                    "Predict only the next action."
                )
            }
        ]
    }
    assert parse_accessibility_tree(record) == [("button", 10.0, 20.0)]
