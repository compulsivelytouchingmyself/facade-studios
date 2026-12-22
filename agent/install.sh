#!/usr/bin/env bash
set -euo pipefail

REPOSITORY="${FACADE_AGENT_REPOSITORY:-compulsivelytouchingmyself/facade-studios}"
REVISION="${FACADE_AGENT_REVISION:-main}"
INSTALL_ROOT="${FACADE_AGENT_HOME:-$HOME/.local/share/facade-agent}"
BIN_ROOT="${FACADE_AGENT_BIN:-$HOME/.local/bin}"
ARCHIVE_URL="${FACADE_AGENT_ARCHIVE_URL:-https://github.com/${REPOSITORY}/archive/${REVISION}.tar.gz}"

command -v python3 >/dev/null 2>&1 || { echo "facade-agent requires python3" >&2; exit 1; }
command -v ssh >/dev/null 2>&1 || { echo "facade-agent requires ssh" >&2; exit 1; }
command -v curl >/dev/null 2>&1 || { echo "facade-agent requires curl" >&2; exit 1; }

tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
mkdir -p "$INSTALL_ROOT" "$BIN_ROOT"
curl -fsSL "$ARCHIVE_URL" | tar -xz --strip-components=2 -C "$tmp_dir" --wildcards '*/agent/*'
rm -rf "$INSTALL_ROOT.new"
mkdir -p "$INSTALL_ROOT.new"
cp -R "$tmp_dir"/. "$INSTALL_ROOT.new"/
rm -rf "$INSTALL_ROOT"
mv "$INSTALL_ROOT.new" "$INSTALL_ROOT"

cat >"$BIN_ROOT/facade" <<EOF
#!/usr/bin/env bash
exec python3 "$INSTALL_ROOT/facade_agent.py" "\$@"
EOF
chmod 0755 "$BIN_ROOT/facade" "$INSTALL_ROOT/facade_agent.py"

echo "Facade Agent Workstation installed at $INSTALL_ROOT"
echo "Launcher: $BIN_ROOT/facade"
case ":$PATH:" in
  *":$BIN_ROOT:"*) ;;
  *) echo "Add this to your shell profile: export PATH=\"$BIN_ROOT:\$PATH\"" ;;
esac
echo "Next: facade connect my-gb10 --ssh 'ssh -p PORT root@HOST -L 8080:localhost:8080'"
