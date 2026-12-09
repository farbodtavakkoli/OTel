import os
import sys

# The recipe folder is not a package; make its modules importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
