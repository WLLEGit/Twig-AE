import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sglang', type=Path, required=True)
    parser.add_argument('--branch', default='twig-ae')
    args = parser.parse_args(argv)
    release = Path(__file__).resolve().parent
    manifest = json.loads((release / 'source.json').read_text())
    patch = release / 'twig.patch'
    if hashlib.sha256(patch.read_bytes()).hexdigest() != manifest['patch_sha256']:
        raise ValueError('Patch checksum mismatch')
    root = args.sglang.resolve(strict=True)
    def git(*parts):
        return subprocess.check_output(['git', '-C', str(root), *parts]).decode().strip()
    if git('status', '--porcelain'):
        raise ValueError('Refuse to change a dirty SGLang checkout')
    if git('rev-parse', 'HEAD') != manifest['base_commit']:
        raise ValueError('Check out exactly ' + manifest['base_commit'] + ' first')
    subprocess.run(['git', '-C', str(root), 'apply', '--check', str(patch)], check=True)
    subprocess.run(['git', '-C', str(root), 'switch', '-c', args.branch], check=True)
    subprocess.run(['git', '-C', str(root), 'apply', '--index', str(patch)], check=True)
    tree = git('write-tree')
    for path, expected in manifest['expected_objects'].items():
        if git('rev-parse', tree + ':' + path) != expected:
            raise ValueError('Patched source differs from the exported commit: ' + path)
    subprocess.run(['git', '-C', str(root), '-c', 'user.name=Twig AE',
        '-c', 'user.email=artifact@localhost', 'commit', '-m',
        'Apply Twig AE source ' + manifest['source_commit']], check=True)
    if git('status', '--porcelain'):
        raise ValueError('The patched checkout is not clean')
    print('Patched source verified: ' + str(root))


if __name__ == '__main__':
    main()
