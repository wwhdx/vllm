#!/usr/bin/env bash
# Forward evb2a's localhost proxy port to the workstation's HTTP proxy.
# Usage: ./evb2a-tunnel.sh {start|status|stop|restart}
# Requires OpenSSH and flock locally, and curl on evb2a for the proxy check.

set -euo pipefail

readonly BOARD=evb2a
readonly LOCAL_PROXY=127.0.0.1:7897
readonly REMOTE_PROXY=127.0.0.1:17890
readonly MIRROR_URL=https://mirrors.ustc.edu.cn/ubuntu-ports/dists/resolute/InRelease
readonly STATE_DIR="${XDG_RUNTIME_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}}/evb2a-tunnel"
readonly CONTROL_SOCKET="$STATE_DIR/ssh.sock"

usage() {
    printf '%s\n' \
        "Usage: ${0##*/} {start|status|stop|restart}" \
        '' \
        '  start    start the SSH tunnel in the background and check the proxy' \
        '  status   check the SSH tunnel and access to the Ubuntu mirror' \
        '  stop     close the SSH tunnel' \
        '  restart  stop and start the SSH tunnel' \
        '' \
        "Board proxy: http://$REMOTE_PROXY (uses the local proxy at $LOCAL_PROXY)"
}

tunnel_ssh() {
    # The background SSH process must not inherit the script's lock.
    ssh -S "$CONTROL_SOCKET" -o BatchMode=yes "$@" 9<&-
}

tunnel_running() {
    tunnel_ssh -O check "$BOARD" >/dev/null 2>&1
}

status_tunnel() {
    if ! tunnel_running; then
        printf 'Tunnel to %s is stopped.\n' "$BOARD"
        return 3
    fi

    printf 'Tunnel is running. Proxy on %s: http://%s\n' "$BOARD" "$REMOTE_PROXY"
    if ! tunnel_ssh -T -o ControlMaster=no -o ClearAllForwardings=yes \
        -o ConnectTimeout=10 "$BOARD" \
        "curl -q -fsSL --max-time 15 --noproxy '' --proxy http://$REMOTE_PROXY -o /dev/null $MIRROR_URL"; then
        printf 'Proxy check failed. Check the local HTTP proxy on %s.\n' "$LOCAL_PROXY" >&2
        return 3
    fi
    printf 'Ubuntu mirror is reachable through the tunnel.\n'
}

start_tunnel() {
    if ! tunnel_running; then
        tunnel_ssh -fNT -o ControlMaster=auto -o ControlPersist=no \
            -o ConnectTimeout=10 -o ExitOnForwardFailure=yes \
            -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
            -R "$REMOTE_PROXY:$LOCAL_PROXY" "$BOARD"
    fi
    status_tunnel
}

stop_tunnel() {
    if tunnel_running; then
        tunnel_ssh -O exit "$BOARD"
    fi
    printf 'Tunnel to %s is stopped.\n' "$BOARD"
}

main() {
    if (( $# != 1 )); then
        usage >&2
        return 2
    fi
    case "$1" in
        -h|--help|help) usage; return ;;
        start|status|stop|restart) ;;
        *) printf 'Unknown command: %s\n' "$1" >&2; usage >&2; return 2 ;;
    esac

    for command in ssh flock; do
        if ! command -v "$command" >/dev/null; then
            printf 'Missing dependency: %s\n' "$command" >&2
            return 2
        fi
    done

    umask 077
    mkdir -p -- "$STATE_DIR"
    exec 9<"$STATE_DIR"
    flock -x 9

    case "$1" in
        start) start_tunnel ;;
        status) status_tunnel ;;
        stop) stop_tunnel ;;
        restart)
            stop_tunnel
            # Give sshd time to release the remote listener.
            sleep 1
            start_tunnel
            ;;
    esac
}

main "$@"
