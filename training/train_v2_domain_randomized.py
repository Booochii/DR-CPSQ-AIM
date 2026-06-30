import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("REVIEW_DOMAIN_RANDOMIZATION", "1")
os.environ.setdefault("REVIEW_VARIANT", "no_time")
os.environ.setdefault("REVIEW_RUN_NAME", "domain_randomized_no_time")
os.environ.setdefault(
    "REVIEW_OUTPUT_ROOT", "outputs_v2/domain_randomization"
)
os.environ.setdefault(
    "REVIEW_CHECKPOINT_ROOT", "checkpoints/domain_randomization"
)

from training.train_v2_computer_review import main


if __name__ == "__main__":
    main()
