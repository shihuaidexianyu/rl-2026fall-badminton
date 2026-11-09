"""在exec前持久化真实PID，供队列崩溃后收养考试/录像进程。"""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--record', type=Path, required=True)
    parser.add_argument('--operation_id', required=True)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('argv', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    argv = args.argv[1:] if args.argv[:1] == ['--'] else args.argv
    if not argv:
        raise ValueError('缺实际执行命令')
    stat = Path(f'/proc/{os.getpid()}/stat').read_text().split()
    record = dict(operation_id=args.operation_id, pid=os.getpid(), process_start_ticks=stat[21], argv=argv)
    args.record.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.record.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(args.record)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    log = args.log.open('a')
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    os.execvpe(argv[0], argv, os.environ)


if __name__ == '__main__':
    main()
