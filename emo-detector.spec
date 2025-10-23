# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['C:\\Users\\34970\\Desktop\\emo\\main.py'],
    pathex=['C:\\Users\\34970\\Desktop\\emo'],
    binaries=[],
    datas=[],
    hiddenimports=['ultralytics', 'numpy'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['torch.cuda', 'torchvision', 'scipy', 'matplotlib', 'PIL.ImageTk', 'IPython', 'jupyter', 'notebook', 'pytest'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='emo-detector',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='emo-detector',
)
