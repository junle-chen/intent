"""Run Intent-OPSD, with optional resumable checkpoints."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))



def load_trainer_main():
    """Load the reviewed resumable trainer only when the run requests it."""
    try:
        config_index = sys.argv.index("--config") + 1
        config = json.loads(Path(sys.argv[config_index]).read_text())
    except (ValueError, IndexError, OSError, json.JSONDecodeError):
        config = {}
    resumable = bool(
        config.get("resume_checkpoint")
        or int(config.get("checkpoint_every", 0))
        or config.get("checkpoint_updates")
    )
    if not resumable:
        from src.opsd.train import main

        return main

    from src.opsd import train
    from src.opsd.resumable_checkpoint import instrument_trainer

    source = instrument_trainer(Path(train.__file__).read_text())
    module = types.ModuleType("src.opsd.train_resumable_runtime")
    module.__file__ = train.__file__
    module.__package__ = "src.opsd"
    exec(compile(source, train.__file__, "exec"), module.__dict__)
    return module.main





if __name__ == "__main__":
    load_trainer_main()()
