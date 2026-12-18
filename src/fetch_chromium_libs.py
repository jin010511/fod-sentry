"""Fetch missing shared libraries for headless Chromium into a local prefix."""
import os
import re
import subprocess
import sys
import urllib.request

POOL = "http://archive.ubuntu.com/ubuntu/pool/main"
PKGS = [
    ("a", "at-spi2-core", "libatspi2.0-0t64"),
    ("a", "atk1.0", "libatk1.0-0t64"),
    ("a", "at-spi2-atk", "libatk-bridge2.0-0t64"),
    ("c", "cups", "libcups2t64"),
    ("d", "dbus", "libdbus-1-3"),
    ("d", "drm", "libdrm2"),
    ("g", "glib2.0", "libglib2.0-0t64"),
    ("g", "glibc", "libc6"),
    ("l", "libx11", "libx11-6"),
    ("l", "libxcb", "libxcb1"),
    ("l", "libxau", "libxau6"),
    ("l", "libxdmcp", "libxdmcp6"),
    ("l", "libxext", "libxext6"),
    ("l", "libxfixes", "libxfixes3"),
    ("l", "libxi", "libxi6"),
    ("l", "libxrender", "libxrender1"),
    ("l", "libxtst", "libxtst6"),
    ("l", "libxcomposite", "libxcomposite1"),
    ("l", "libxdamage", "libxdamage1"),
    ("l", "libxrandr", "libxrandr2"),
    ("l", "libxkbcommon", "libxkbcommon0"),
    ("m", "mesa", "libgbm1"),
    ("p", "pango1.0", "libpango-1.0-0"),
    ("p", "pango1.0", "libpangocairo-1.0-0"),
    ("p", "pango1.0", "libpangoft2-1.0-0"),
    ("c", "cairo", "libcairo2"),
    ("p", "pixman", "libpixman-1-0"),
    ("f", "fontconfig", "libfontconfig1"),
    ("h", "harfbuzz", "libharfbuzz0b"),
    ("g", "graphite2", "libgraphite2-3"),
    ("t", "thai", "libthai0"),
    ("l", "libdatrie", "libdatrie1"),
    ("f", "fribidi", "libfribidi0"),
    ("b", "brotli", "libbrotli1"),
    ("w", "wayland", "libwayland-client0"),
    ("w", "wayland", "libwayland-server0"),
    ("w", "wayland", "libwayland-cursor0"),
    ("w", "wayland", "libwayland-egl1"),
    ("e", "epoxy", "libepoxy0"),
    ("a", "alsa-lib", "libasound2t64"),
    ("f", "freetype", "libfreetype6"),
]

OUT = "/workspace/tmp/debs2"
os.makedirs(OUT, exist_ok=True)


def listing(path):
    try:
        html = urllib.request.urlopen(path, timeout=30).read().decode("utf-8", "ignore")
    except Exception as e:
        print("listing fail", path, e)
        return []
    return re.findall(r'href="([^"]+\.deb)"', html)


def main():
    got = 0
    for letter, dirname, pkg in PKGS:
        idx = f"{POOL}/{letter}/{dirname}/"
        files = [f for f in listing(idx) if f.startswith(pkg + "_") and "amd64" in f and "musl" not in f]
        if not files:
            print("no file", pkg)
            continue
        files.sort()
        fn = files[-1]
        dst = os.path.join(OUT, fn)
        if os.path.exists(dst):
            got += 1
            continue
        try:
            urllib.request.urlretrieve(idx + fn, dst)
            got += 1
        except Exception as e:
            print("dl fail", fn, e)
    print("downloaded", got, "of", len(PKGS))
    for fn in os.listdir(OUT):
        if fn.endswith(".deb"):
            subprocess.run(["dpkg-deb", "-x", os.path.join(OUT, fn), os.path.join(OUT, "root")],
                           check=False)


if __name__ == "__main__":
    main()
