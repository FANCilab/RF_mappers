"""Figure browser for the RF-mapping figures in ./MOsRoot and ./NM036Root, published on the internet through a
Cloudflare quick tunnel.

    python GUI/app.py               # load the figures, serve http://127.0.0.1:8765, open the tunnel
    python GUI/app.py --no-tunnel   # local only

The figures are those plot_session saved inside each session: alf/FOV_XX/average_rf/figures/#revision#/ and, all FOVs
pooled, alf/average_rf/figures/#revision#/; of each, the latest revision is shown.
The "Time courses" figures (RF kernels of the good RFs per session, and all sessions pooled) come from ./MOsTimeCourses.
Every figure (PNG and SVG) is read into memory once at start; requests are answered from memory, so
only files loaded at start can be served (restart to pick up new plots). The tunnel is outbound only (no open
port): cloudflared prints a random https://<name>.trycloudflare.com address, repeated here once it is up.
Anyone with that address can see the figures until the app stops (Ctrl+C stops server and tunnel).
cloudflared is taken from GUI/bin/cloudflared.exe, else from the PATH.
"""
import argparse
import json
import re
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

GUI = Path(__file__).parent
PROJECT = GUI.parent
TIME_COURSES = PROJECT / "MOsTimeCourses"  # pooled RF kernels of the good RFs, "Time courses" tab
ONE_ROOTS = [PROJECT / "MOsRoot", PROJECT / "NM036Root"]  # sessions with their RF results and figures
CONTENT_TYPES = {".png": "image/png", ".svg": "image/svg+xml"}
FIGURE_PREFIX = "_ss_averageRFFigure."  # figure files: _ss_averageRFFigure.<name>.png/.svg

files = {}   # <ONE root name>/<path in it> -> bytes
pages = {}   # "/" and "/api/figures" -> (bytes, content type)


def run_summary(session_path, fov_revisions):
    """Preprocessing label and significant / good counts of the plotted run, from its meta.json files."""
    settings, significant, good = None, 0, 0
    for fov, revision in fov_revisions.items():
        meta_path = session_path / "alf" / fov / "average_rf" / f"#{revision}#" / "_ss_averageRFRun.meta.json"
        meta = json.loads(meta_path.read_text())
        settings = meta["settings"]
        significant += meta["counts"]["significant"]
        good += meta["counts"]["good"]
    if settings is None:
        return {}
    if settings["signal"] == "traces":
        label = f"traces, σ {settings['smoothing_sigma']}, HP {settings['high_pass_s']} s"
    else:
        label = f"deconvolved, σ {settings['deconv_smoothing_sigma']}"
    return {"preprocessing": label, "significant": significant, "good": good, "shifts": settings["n_shifts"]}


def load():
    """Read every figure into memory and build the figure index."""
    figures, sessions = [], []
    for root in ONE_ROOTS:
        for pooled in sorted(root.glob("*/*/*/alf/average_rf/figures")):  # sessions plotted by plot_session
            session_path = pooled.parents[2]
            session = session_path.relative_to(root).as_posix()
            # Latest figure revision of the pooled FOVs ("session") and of each FOV
            folders = {"session": pooled}
            folders |= {fov.name: fov / "average_rf" / "figures"
                        for fov in sorted(session_path.glob("alf/FOV_*")) if (fov / "average_rf" / "figures").is_dir()}
            fov_revisions = {}
            for scope, folder in folders.items():
                revision_folder = max(folder.glob("#*#"))
                revision = revision_folder.name.strip("#")
                if scope != "session":
                    fov_revisions[scope] = revision
                for path in sorted(revision_folder.glob(f"{FIGURE_PREFIX}*.png")):
                    png = f"{root.name}/{path.relative_to(root).as_posix()}"
                    files[png] = path.read_bytes()
                    svg = path.with_suffix(".svg")
                    if svg.exists():
                        files[png[:-4] + ".svg"] = svg.read_bytes()
                    figures.append({"session": session, "scope": scope, "revision": revision,
                                    "name": path.name[len(FIGURE_PREFIX):-len(".png")], "png": png,
                                    "svg": png[:-4] + ".svg" if svg.exists() else None})
            sessions.append({"session": session, "fovs": sorted(fov_revisions),
                             **run_summary(session_path, fov_revisions)})

    # Time courses, served as timecourses/<path>: <subject>/<date>/<number>/timeCourses.png is a session figure,
    # allSessions.png the pooled one
    time_courses = []
    for path in sorted(TIME_COURSES.rglob("*")):
        if path.suffix not in CONTENT_TYPES:
            continue
        relative = path.relative_to(TIME_COURSES)
        files[f"timecourses/{relative.as_posix()}"] = path.read_bytes()
        if path.suffix != ".png":
            continue
        svg = relative.with_suffix(".svg")
        figure = {"name": relative.stem, "png": f"timecourses/{relative.as_posix()}",
                  "svg": f"timecourses/{svg.as_posix()}" if (TIME_COURSES / svg).exists() else None,
                  "note": "rf_time_limits (-0.5, 1.5) s, 500 shifts"}
        if len(relative.parts) == 4:
            figures.append({"session": "/".join(relative.parts[:3]), "scope": "session", **figure})
        else:
            time_courses.append(figure)
    pages["/api/figures"] = (json.dumps({"sessions": sessions, "figures": figures, "timeCourses": time_courses}).encode(),
                             "application/json")
    pages["/"] = ((GUI / "index.html").read_bytes(), "text/html; charset=utf-8")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        path = unquote(url.path)
        if path in pages:
            body, content_type = pages[path]
            cache = "no-cache"
        elif path.startswith("/fig/") and path[5:] in files:  # only files loaded at start; no disk access
            body, content_type = files[path[5:]], CONTENT_TYPES[Path(path).suffix]
            cache = "public, max-age=86400"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        if url.query == "download":
            self.send_header("Content-Disposition", f'attachment; filename="{Path(path).name}"')
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def start_tunnel(port):
    """Start a Cloudflare quick tunnel to the local server; print its public address when it appears."""
    exe = GUI / "bin" / "cloudflared.exe"
    exe = str(exe) if exe.exists() else shutil.which("cloudflared")
    if exe is None:
        print("cloudflared not found (GUI/bin/cloudflared.exe or PATH); serving locally only")
        return None
    # HTTP/2 over TCP: networks that block outbound UDP (QUIC) otherwise keep the tunnel from connecting
    process = subprocess.Popen([exe, "tunnel", "--no-autoupdate", "--protocol", "http2", "--url", f"http://127.0.0.1:{port}"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

    def watch():  # keeps reading cloudflared's log so it never blocks
        for line in process.stderr:
            match = re.search(r"https://[-a-z0-9]+\.trycloudflare\.com", line)
            if match:
                print(f"Public address: {match.group(0)}", flush=True)

    threading.Thread(target=watch, daemon=True).start()
    return process


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-tunnel", action="store_true")
    args = parser.parse_args()

    load()
    print(f"Loaded {len(files)} files ({sum(map(len, files.values())) / 1e6:.0f} MB) from "
          f"{', '.join(root.name for root in ONE_ROOTS)} and {TIME_COURSES.name}", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Local address: http://127.0.0.1:{args.port}", flush=True)
    tunnel = None if args.no_tunnel else start_tunnel(args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if tunnel:
            tunnel.terminate()
