import sys
from pathlib import Path
from score import score_frozen_batch
result=score_frozen_batch(Path(__file__).resolve().parent,sys.argv[1],sys.argv[2:])
print(__import__('json').dumps(result))
