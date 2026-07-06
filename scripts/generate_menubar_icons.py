"""Regenerate the menu bar status icons in assets/ from SF Symbols.

Run whenever you want to change which symbols/colors the menu bar uses:

    .venv/bin/python scripts/generate_menubar_icons.py

The PNGs are checked in (and shipped into MeetingRecorder.app via
setup_recorder_app.py's DATA_FILES), so this only needs re-running when the
icon design changes — not at build or install time.

The idle/processing icons are rendered pure black on transparent and displayed
by rumps with template=True, which lets macOS recolor them for light/dark menu
bars and the menu-open highlight (the same mechanism Zoom, Claude, etc. use).
The recording icon is rendered red and displayed with template=None so it
stays red as a recording indicator.
"""

from __future__ import annotations

from pathlib import Path

import AppKit

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

# Rendered at 128px but displayed at 20x20 points (rumps' _nsimage_from_file
# default), so the bitmap has plenty of resolution for retina menu bars.
CANVAS_PX = 128
MARGIN_PX = 6

RECORDING_RED = AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(1.0, 0.23, 0.19, 1.0)

ICONS = [
    # (filename, SF Symbol name, tint color or None for black/template)
    ("menubar_idle.png", "mic", None),
    ("menubar_recording.png", "record.circle.fill", RECORDING_RED),
    ("menubar_processing.png", "waveform", None),
]


def render_symbol(symbol_name: str, out_path: Path, color=None) -> None:
    symbol = AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol_name, None)
    if symbol is None:
        raise SystemExit(f"SF Symbol not found on this macOS version: {symbol_name}")
    config = AppKit.NSImageSymbolConfiguration.configurationWithPointSize_weight_(
        96, AppKit.NSFontWeightMedium
    )
    symbol = symbol.imageWithSymbolConfiguration_(config)

    rep = AppKit.NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
        None, CANVAS_PX, CANVAS_PX, 8, 4, True, False, AppKit.NSCalibratedRGBColorSpace, 0, 0
    )
    ctx = AppKit.NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep)
    AppKit.NSGraphicsContext.saveGraphicsState()
    AppKit.NSGraphicsContext.setCurrentContext_(ctx)

    # Fit the symbol (which is rarely square) centered inside the canvas.
    sym_w, sym_h = symbol.size()
    avail = CANVAS_PX - 2 * MARGIN_PX
    scale = min(avail / sym_w, avail / sym_h)
    draw_w, draw_h = sym_w * scale, sym_h * scale
    draw_rect = AppKit.NSMakeRect((CANVAS_PX - draw_w) / 2, (CANVAS_PX - draw_h) / 2, draw_w, draw_h)
    symbol.drawInRect_fromRect_operation_fraction_(
        draw_rect, AppKit.NSZeroRect, AppKit.NSCompositingOperationSourceOver, 1.0
    )

    if color is not None:
        color.set()
        AppKit.NSRectFillUsingOperation(
            AppKit.NSMakeRect(0, 0, CANVAS_PX, CANVAS_PX), AppKit.NSCompositingOperationSourceAtop
        )

    AppKit.NSGraphicsContext.restoreGraphicsState()

    png = rep.representationUsingType_properties_(AppKit.NSBitmapImageFileTypePNG, {})
    png.writeToFile_atomically_(str(out_path), True)
    print(f"wrote {out_path}")


def main() -> None:
    ASSETS_DIR.mkdir(exist_ok=True)
    for filename, symbol_name, color in ICONS:
        render_symbol(symbol_name, ASSETS_DIR / filename, color)


if __name__ == "__main__":
    main()
