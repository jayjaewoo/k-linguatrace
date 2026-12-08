"""실행기: 포터블 파이썬은 현재 폴더를 import 경로에 넣지 않으므로 이 파일로 단계 모듈을 실행한다.
사용: ..\\설치된 로컬 AI\\runtime\\python.exe kl.py <모듈> [인자...]   예) kl.py orders"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
mod = sys.argv[1]
sys.argv = [mod] + sys.argv[2:]
runpy.run_module("src." + mod, run_name="__main__", alter_sys=True)
