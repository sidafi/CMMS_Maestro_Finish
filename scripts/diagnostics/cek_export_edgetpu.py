import pefile

DLL = r"C:\Windows\System32\edgetpu.dll"

pe = pefile.PE(DLL)

print("=" * 60)
print("EXPORT edgetpu.dll")
print("=" * 60)

if not hasattr(pe, "DIRECTORY_ENTRY_EXPORT"):
    print("DLL TIDAK MEMILIKI EXPORT TABLE")
else:
    exports = pe.DIRECTORY_ENTRY_EXPORT.symbols

    for exp in exports:
        if exp.name:
            name = exp.name.decode("utf-8", errors="replace")
            print(name)
        else:
            print(f"ORDINAL_{exp.ordinal}")

    print("=" * 60)
    print("TOTAL EXPORT:", len(exports))