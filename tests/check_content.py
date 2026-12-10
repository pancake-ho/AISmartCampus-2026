"""testbed/tests/check_content.py — 콘텐츠 폴더 전수 점검: manifest.json·sizes.json 과 live/*.m4s 의 존재·크기를 전부 대조한다 (10-17).
   PC/맥으로 복사한 뒤 0 바이트·잘린 파일이 있으면(VS Code 폴더 다운로드가 중간에 끊기는 경우) 서버 기동 점검(9개 표본)에 걸리거나 세그먼트 전송이 500 으로 막힌다.
사용:  python3 tests/check_content.py [content_dir] [--list bad.txt]      기본 content_dir = testbed/content
       종료 코드 0 = 이상 없음, 1 = 누락/크기 불일치 있음 (목록을 --list 파일로 저장해 그 파일들만 다시 복사)"""
import argparse, json, os, sys

TB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check(content: str):
    man = json.load(open(os.path.join(content, 'manifest.json'))); sizes = json.load(open(os.path.join(content, 'sizes.json')))
    live = os.path.join(content, 'live'); n_seg = int(man['n_segments']); bad, by_level = [], {}
    for k in range(1, 21):
        f = os.path.join(live, f'init-{k - 1}.m4s')
        if not os.path.exists(f) or os.path.getsize(f) == 0:
            bad.append((f'live/init-{k - 1}.m4s', os.path.getsize(f) if os.path.exists(f) else -1, None))
        for n in range(1, n_seg + 1):
            f = os.path.join(live, f'chunk-{k - 1}-{n:05d}.m4s'); exp = int(sizes[str(k)][n - 1])
            have = os.path.getsize(f) if os.path.exists(f) else -1
            if have != exp:
                bad.append((f'live/chunk-{k - 1}-{n:05d}.m4s', have, exp)); by_level[k] = by_level.get(k, 0) + 1
    return n_seg, bad, by_level


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('content', nargs='?', default=os.path.join(TB, 'content'))
    ap.add_argument('--list', default=None, help='문제 파일 목록을 쓸 경로 (상대 경로 한 줄에 하나)')
    a = ap.parse_args()
    n_seg, bad, by_level = check(a.content)
    total = 20 * n_seg + 20
    print(f"{a.content}: {n_seg} segments × 20 levels (+20 init) = {total} files;  problems: {len(bad)}")
    if bad:
        zero = sum(1 for b in bad if b[1] == 0); missing = sum(1 for b in bad if b[1] == -1); trunc = len(bad) - zero - missing
        print(f"  0-byte {zero}, missing {missing}, size mismatch {trunc};  by level: " + ', '.join(f'L{k}: {v}' for k, v in sorted(by_level.items())))
        for b in bad[:10]:
            print(f"    {b[0]}  have {b[1]}  expected {b[2]}")
        if len(bad) > 10:
            print(f"    ... {len(bad) - 10} more")
        if a.list:
            open(a.list, 'w').write('\n'.join(b[0] for b in bad) + '\n'); print(f"  list written: {a.list}")
        sys.exit(1)
    print("  OK — all files present with the expected sizes")


if __name__ == '__main__':
    main()
