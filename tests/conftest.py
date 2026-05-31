"""让 tests 能 import gkd 包(把项目根加入 sys.path)。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
