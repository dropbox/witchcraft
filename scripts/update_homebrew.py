"""Update the Pickbrain tap from a published GitHub release using gh."""

import argparse
import base64
import difflib
import json
import os
import re
import subprocess

SOURCE = 'dropbox/witchcraft'
FORMULA = 'repos/jacobgorm/homebrew-pickbrain/contents/Formula/pickbrain.rb'


def update(formula, version, assets):
    current, = re.findall(r'^  version "(\d+\.\d+\.\d+)"$', formula, re.M)
    if tuple(map(int, current.split('.'))) > tuple(map(int, version.split('.'))):
        raise SystemExit(f'Refusing to downgrade {current} to {version}')

    result = formula.replace(f'  version "{current}"', f'  version "{version}"', 1)
    for arch in ('arm64', 'x86_64'):
        name = f'pickbrain-{version}-macos-{arch}.tar.gz'
        digest, = [a['digest'] for a in assets if a['name'] == name]
        if not re.fullmatch(r'sha256:[0-9a-f]{64}', digest or ''):
            raise SystemExit(f'Missing or invalid GitHub digest for {name}')
        # Match by URL rather than assuming a particular order of CPU blocks.
        pattern = rf'(-macos-{arch}\.tar\.gz"\n +sha256 ")[0-9a-f]{{64}}"'
        result, count = re.subn(pattern, rf'\g<1>{digest[7:]}"', result)
        if count != 1:
            raise SystemExit(f'Expected one checksum for {arch}, found {count}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'v\d+\.\d+\.\d+', args.tag):
        parser.error('expected vX.Y.Z')

    # Use the workflow token for release metadata, the tap token only for the tap.
    token = os.environ.pop('HOMEBREW_TAP_TOKEN', '')
    if os.getenv('GITHUB_ACTIONS') and not token:
        raise SystemExit('Set HOMEBREW_TAP_TOKEN with Contents: write on jacobgorm/homebrew-pickbrain')
    release = json.loads(subprocess.check_output([
        'gh', 'api', f'repos/{SOURCE}/releases/tags/{args.tag}'
    ]))
    if release['draft'] or release['prerelease']:
        raise SystemExit('Expected a published stable release')
    if token:
        os.environ['GH_TOKEN'] = token
    file = json.loads(subprocess.check_output(['gh', 'api', FORMULA]))
    original = base64.b64decode(file['content']).decode()
    result = update(original, args.tag[1:], release['assets'])
    if original == result:
        print('Formula already up to date')
        return
    print(''.join(difflib.unified_diff(original.splitlines(True), result.splitlines(True))))
    if not args.dry_run:
        # GitHub rejects the write if the formula changed since our read.
        subprocess.run(['gh', 'api', '--method', 'PUT', FORMULA, '--input', '-',
                        '--jq', '.commit.html_url'], check=True, text=True, input=json.dumps({
            'message': f'Update pickbrain to {args.tag}',
            'sha': file['sha'],
            'content': base64.b64encode(result.encode()).decode(),
        }))


if __name__ == '__main__':
    main()
