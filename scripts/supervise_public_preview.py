#!/usr/bin/env python3
"""Supervise only the isolated gallery and its separate Cloudflare connector."""
import argparse
import fcntl
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


def origin_ready(port, expected):
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=1)
    try:
        connection.request('HEAD', '/pilot_preview.html')
        response = connection.getresponse()
        return (response.status == 200 and response.getheader('ETag') == '"' + expected['sha256'] + '"'
                and response.getheader('Content-Length') == str(expected['bytes']))
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def terminate(child):
    if child and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def run(config_path):
    config_path = Path(config_path).resolve(strict=True)
    config = json.loads(config_path.read_text())
    state = Path(config['state_dir']).resolve()
    state.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(state, 0o700)
    with (state / 'supervisor.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        token = Path(config['token_file']).resolve(strict=True)
        if token.stat().st_mode & 0o077:
            raise ValueError('Tunnel token must be readable only by its owner')
        port = config.get('port', 8766)
        if port != 8766:
            raise ValueError('The dedicated public deployment uses port8766 only')
        # Parent retains the listening socket even while the child is down, so
        # a different process cannot take this port and receive tunnel traffic.
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(('127.0.0.1', port))
        listener.listen(16)
        manifest = json.loads(Path(config['manifest']).read_text())
        expected = next(row for row in manifest['files'] if row['url'] == '/pilot_preview.html')
        commands = {
            'server': [sys.executable, str(Path(__file__).with_name('serve_public_preview.py')),
                       '--root', config['site_root'], '--manifest', config['manifest'],
                       '--port', str(port), '--listen-fd', str(listener.fileno())],
            'tunnel': [config.get('cloudflared', '/usr/bin/cloudflared'), 'tunnel', '--no-autoupdate',
                       '--metrics', config.get('metrics', '127.0.0.1:20246'), '--loglevel', 'info',
                       'run', '--token-file', str(token), '--url', 'http://127.0.0.1:' + str(port)],
        }
        stopping = False
        children, restart_after = {}, {}
        server_ready = False

        def start(name):
            log = state / (name + '.log')
            if log.exists() and log.stat().st_size > 5 * 1024 * 1024:
                log.replace(log.with_suffix('.log.previous'))
            fd = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            with os.fdopen(fd, 'a') as stream:
                child = subprocess.Popen(commands[name], stdin=subprocess.DEVNULL, stdout=stream,
                                         stderr=subprocess.STDOUT, close_fds=True,
                                         pass_fds=(listener.fileno(),) if name == 'server' else ())
            children[name] = child
            (state / (name + '.pid')).write_text(str(child.pid) + '\n')

        def stop(signum, frame):
            nonlocal stopping
            stopping = True

        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, stop)
        (state / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
        try:
            while not stopping:
                server = children.get('server')
                if server and server.poll() is not None:
                    children.pop('server')
                    server_ready = False
                    terminate(children.pop('tunnel', None))
                    restart_after['server'] = time.monotonic() + 5
                if 'server' not in children and time.monotonic() >= restart_after.get('server', 0):
                    start('server')
                server = children.get('server')
                if server and server.poll() is None and not server_ready:
                    server_ready = origin_ready(port, expected) and server.poll() is None
                if server_ready and server and server.poll() is None:
                    tunnel = children.get('tunnel')
                    if tunnel and tunnel.poll() is not None:
                        children.pop('tunnel')
                        restart_after['tunnel'] = time.monotonic() + 5
                    if 'tunnel' not in children and time.monotonic() >= restart_after.get('tunnel', 0):
                        start('tunnel')
                else:
                    terminate(children.pop('tunnel', None))
                time.sleep(0.25)
        finally:
            terminate(children.get('tunnel'))
            terminate(children.get('server'))
            listener.close()
            (state / 'supervisor.pid').unlink(missing_ok=True)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    raise SystemExit(run(parser.parse_args().config))
