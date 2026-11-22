#!/usr/bin/env python3
"""Copy only the private preview's explicitly linked media into a new static site."""
import argparse
import hashlib
from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from urllib.parse import urlsplit


class MediaLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.videos = set()
        self.links = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'video' and 'src' in attrs:
            self.videos.add(attrs['src'])
        if tag == 'a' and 'href' in attrs and not attrs['href'].startswith('#'):
            self.links.add(attrs['href'])
        if tag in ('script', 'iframe', 'object', 'embed', 'base', 'form'):
            raise ValueError('The public gallery must be static HTML/video only')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def build(source, output, manifest):
    source, output, manifest = (Path(p).resolve() for p in (source, output, manifest))
    if output.exists() or manifest.exists():
        raise FileExistsError('Use a fresh site directory and manifest')
    if manifest.is_relative_to(output) or output.is_relative_to(source.parent):
        raise ValueError('Keep the public snapshot separate from the private data tree and its manifest outside the site')
    content = source.read_text()
    parser = MediaLinks()
    parser.feed(content)
    if not parser.videos or parser.links != parser.videos:
        raise ValueError('Every non-navigation link must identify exactly a listed video')
    assets = []
    for url in sorted(parser.videos):
        parts = urlsplit(url)
        relative = PurePosixPath(parts.path)
        if (parts.scheme or parts.netloc or parts.query or parts.fragment
                or relative.is_absolute() or str(relative) != url
                or any(p in ('', '.', '..') or p.startswith('.') for p in relative.parts)
                or not re.fullmatch(r'[A-Za-z0-9_./-]+\.mp4', url)):
            raise ValueError('Unexpected media URL')
        original = (source.parent / relative).resolve(strict=True)
        if not original.is_relative_to(source.parent) or not original.is_file():
            raise ValueError('Media must resolve within the existing private data root')
        assets.append((url, original, digest(original)))
    # The private builder uses this phrase for access approval. Public captions
    # must not imply that download access is a redistribution license.
    content = content.replace('授权发布的 3D 手部与物体动作', '数据集提供的 3D 手部与物体动作')
    content = re.sub(r'<p class="path">.*?</p>', '', content)
    notice = ('<p class="notice">这是无需登录的只读展示页。仅提供本页列出的视频；'
              '播放视频也意味着访客可以下载视频。动作标签和匿名用户 ID 来自数据集；'
              '重建、重定向与回放不代表个性化任务成功。'
              '数据集及模型原文件、账户信息、代码和编辑器不在此站点中。</p>')
    content = content.replace('<main><h1>', '<main>' + notice + '<h1>', 1)
    sources = [
        ('ActionSense', 'https://action-sense.csail.mit.edu/', 'CC BY-NC-SA 4.0'),
        ('AUTSL', 'https://chalearnlap.cvc.uab.cat/dataset/40/description/', 'Academic/research; noncommercial'),
        ('EPIC-KITCHENS', 'https://epic-kitchens.github.io/', 'CC BY-NC 4.0'),
        ('WLASL', 'https://dxli94.github.io/WLASL/', 'C-UDA; computational use agreement'),
        ('NTU RGB+D', 'https://rose1.ntu.edu.sg/dataset/actionRecognition/', 'Academic noncommercial terms; redistribution restrictions'),
        ('ARCTIC', 'https://arctic.is.tue.mpg.de/', 'Research/noncommercial dataset terms'),
        ('NVIDIA Video-to-Data', 'https://github.com/nvidia-isaac/video_to_data', 'Demo data: CC BY 4.0'),
    ]
    footer = '<section><h2>数据来源与许可</h2><p>本页不授予数据集的再分发或商业使用许可。使用须遵守各来源条款。</p><ul>'
    footer += ''.join(f'<li><a href="{escape(url)}" rel="noreferrer">{escape(name)}</a> — {escape(license)}</li>'
                      for name, url, license in sources)
    footer += '</ul></section>'
    content = content.replace('</main>', footer + '</main>')
    output.mkdir(parents=True)
    files = []
    for url, original, expected in assets:
        target = output / url
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target, follow_symlinks=False)
        if target.is_symlink() or digest(target) != expected:
            raise ValueError('Copied media differs from its reviewed source')
        files.append({'url': '/' + url, 'path': url, 'sha256': expected, 'bytes': target.stat().st_size})
    page = output / 'pilot_preview.html'
    page.write_text(content)
    files.insert(0, {'url': '/pilot_preview.html', 'path': page.name, 'sha256': digest(page), 'bytes': page.stat().st_size})
    manifest.parent.mkdir(parents=True, exist_ok=True)
    record = {'format': 'persona_robot_bench.public_gallery.v1', 'files': files}
    with manifest.open('x') as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')
    return {'files': len(files), 'videos': len(assets), 'bytes': sum(f['bytes'] for f in files),
            'public_root': str(output), 'manifest': str(manifest)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1] / 'data/pilot_preview.html')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(build(args.source, args.output, args.manifest), indent=2))


if __name__ == '__main__':
    main()
