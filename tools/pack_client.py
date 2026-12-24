#!/usr/bin/env python3
"""Zip dist/<BIN_NAME> with a README (and, on Windows, graphics-API launchers) into dist/<OUT_NAME>.

Environment: BIN_NAME, OUT_NAME, OS_NAME ("Windows" / "Linux"). Run from the directory that holds `dist/`.
"""
import os
import sys
import zipfile

README = """Horizon + Homium (Horizon Rust Optimizer 6.0.0)
================================================
1. Install Minecraft: Java Edition 26.3 with the official launcher and start it once
   (Horizon reads versions/, libraries/ and assets/ from that folder).
   Another folder: set HORIZON_MINECRAFT_DIR or pass --minecraft-dir.
2. Start the client.

Low FPS or a black window?  Pick the graphics API by hand:
   HORIZON_GRAPHICS_API=vulkan | dx12 | opengl      (default: auto)
On Windows use Start-DX12.bat / Start-Vulkan.bat / Start-OpenGL.bat.
Make sure the game runs on your dedicated GPU
(Windows Settings > System > Display > Graphics).

Homium options: Options > Mods > Horizon Rust Optimizer (F8 statistics, F9 presets).
"""


def add(archive, name, data, mode=0o644):
    info = zipfile.ZipInfo(name, date_time=(2024, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = mode << 16
    archive.writestr(info, data)


def main():
    bin_name = os.environ["BIN_NAME"]
    out_name = os.environ["OUT_NAME"]
    windows = os.environ.get("OS_NAME") == "Windows"
    binary = os.path.join("dist", bin_name)
    size = os.path.getsize(binary)
    if size < 5 * 1024 * 1024:
        sys.exit(f"{bin_name} is only {size} bytes: the build looks broken")
    with zipfile.ZipFile(os.path.join("dist", out_name), "w", zipfile.ZIP_DEFLATED) as archive:
        with open(binary, "rb") as f:
            add(archive, bin_name, f.read(), 0o755)
        add(archive, "README.txt", README.replace("\n", "\r\n") if windows else README)
        if windows:
            for label, api in (("DX12", "dx12"), ("Vulkan", "vulkan"), ("OpenGL", "opengl")):
                bat = f'@echo off\r\nset HORIZON_GRAPHICS_API={api}\r\n"%~dp0{bin_name}" %*\r\n'
                add(archive, f"Start-{label}.bat", bat)
    print("Created", os.path.join("dist", out_name), f"({size} bytes binary)")


if __name__ == "__main__":
    main()
