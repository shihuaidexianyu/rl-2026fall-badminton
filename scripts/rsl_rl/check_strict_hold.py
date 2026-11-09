"""严格稳态准备的真实功能、奖励、冻结考试、接触与视频入口。"""
import runpy
import sys
from pathlib import Path

if __name__ == '__main__':
    sys.argv.append('--strict_hold')
    runpy.run_path(str(Path(__file__).with_name('check_recovery.py')), run_name='__main__')
