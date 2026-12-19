pkgname=wprs-git
pkgver=r34.64c01e1
pkgrel=1
pkgdesc="Like xpra, but for Wayland, and written in Rust."
arch=(x86_64 aarch64)
url="https://github.com/wayland-transpositor/wprs"
license=('Apache-2.0')
depends=(
	gcc-libs
	glibc
	libxkbcommon
	python
	wayland
)
makedepends=(
	cargo
	cmake
	git
	pkgconf
)
makedepends_x86_64=(nasm)
optdepends=(
	'dbus: session lock monitoring over D-Bus in wprsc'
	'openssh: SSH tunneling in the wprs launcher'
	'pipewire: live desktop shadowing via wprs-shadow'
	'xdg-desktop-portal: live desktop shadowing via wprs-shadow'
	'xdg-utils: default URL opener for wprs-open'
	'xorg-xwayland: X11 application support via xwayland-xdg-shell'
	'xwayland-satellite: alternative XWayland backend'
)
# Keep `.symtab` and `.debug_*` sections intact so packaged binaries produce
# symbolized stack traces with `file:line:col` and inlined frames on panic;
# `package()` compresses DWARF sections with zlib (`SHF_COMPRESSED`).
options=(!strip)
provides=("wprs")
conflicts=("wprs")
source=('wprs::git+https://github.com/wayland-transpositor/wprs.git')
sha256sums=('SKIP')

pkgver() {
	cd "$srcdir/wprs"

# Git, tags available
#printf "%s" "$(git describe --long | sed 's/\([^-]*-\)g/r\1/;s/-/./g')"

# Git, no tags available
	printf "r%s.%s" "$(git rev-list --count HEAD)" "$(git rev-parse --short HEAD)"
}

prepare() {
	cd "$srcdir/wprs"
	export CARGO_TARGET_DIR=target
	cargo fetch --locked --target "$(rustc -vV | sed -n 's/host: //p')"
}

build() {
	cd "$srcdir/wprs"
	export CARGO_TARGET_DIR=target
	# Arch's makepkg.conf enables GCC `-flto=auto`, which emits slim GIMPLE-only
	# objects in C/C++ staticlibs (zstd, libjpeg-turbo, SVT-AV1, C shims) that
	# rustc's linker cannot read without `-ffat-lto-objects`.
	export CFLAGS="${CFLAGS:+$CFLAGS }-ffat-lto-objects"
	export CXXFLAGS="${CXXFLAGS:+$CXXFLAGS }-ffat-lto-objects"
	cargo build --workspace --frozen --profile=release-lto --bins
}

package() {
	cd "$srcdir/wprs"
	install -Dm755 wprs "$pkgdir/usr/bin/wprs"
	install -Dm755 wprs-portable-session "$pkgdir/usr/bin/wprs-portable-session"
	install -Dm755 target/release-lto/wprs-open "$pkgdir/usr/bin/wprs-open"
	install -Dm755 target/release-lto/wprs-replay "$pkgdir/usr/bin/wprs-replay"
	install -Dm755 target/release-lto/wprs-shadow "$pkgdir/usr/bin/wprs-shadow"
	install -Dm755 target/release-lto/wprs-tray "$pkgdir/usr/bin/wprs-tray"
	install -Dm755 target/release-lto/wprsc "$pkgdir/usr/bin/wprsc"
	install -Dm755 target/release-lto/wprsd "$pkgdir/usr/bin/wprsd"
	install -Dm755 target/release-lto/xwayland-xdg-shell "$pkgdir/usr/bin/xwayland-xdg-shell"
	for bin in "$pkgdir/usr/bin/"*; do
		if readelf -h "$bin" >/dev/null 2>&1; then
			objcopy --compress-debug-sections=zlib "$bin"
		fi
	done
	install -Dm644 wprs-desktop.service "$pkgdir/usr/lib/systemd/user/wprs-desktop.service"
	install -Dm644 wprs-shadow.service "$pkgdir/usr/lib/systemd/user/wprs-shadow.service"
	install -Dm644 wprs-tray.service "$pkgdir/usr/lib/systemd/user/wprs-tray.service"
	install -Dm644 wprsd.service "$pkgdir/usr/lib/systemd/user/wprsd.service"
	install -Dm644 wprsd.socket "$pkgdir/usr/lib/systemd/user/wprsd.socket"
	install -Dm644 xwayland-xdg-shell.service "$pkgdir/usr/lib/systemd/user/xwayland-xdg-shell.service"
	install -Dm644 debian/50-wprsd.preset "$pkgdir/usr/lib/systemd/user-preset/50-wprsd.preset"
	install -Dm644 fidofwd/udev/71-fidofwd.rules "$pkgdir/usr/lib/udev/rules.d/71-fidofwd.rules"
	install -Dm644 wprs-portable.desktop "$pkgdir/usr/share/wayland-sessions/wprs-portable.desktop"
}
