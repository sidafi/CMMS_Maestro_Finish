import ctypes

DLL = r"C:\Windows\System32\edgetpu.dll"

print("=" * 60)
print("TEST NATIVE EDGETPU DELEGATE")
print("=" * 60)

dll = ctypes.WinDLL(DLL)

print("DLL berhasil dimuat")
print("Handle:", dll._handle)

# ==========================================================
# Versi runtime
# ==========================================================

dll.edgetpu_version.restype = ctypes.c_char_p

version = dll.edgetpu_version()

print("\nRuntime:")
print(version.decode("utf-8", errors="replace"))

# ==========================================================
# Cek fungsi delegate
# ==========================================================

print("\nExport API:")

print(
    "edgetpu_create_delegate:",
    hasattr(dll, "edgetpu_create_delegate")
)

print(
    "edgetpu_free_delegate:",
    hasattr(dll, "edgetpu_free_delegate")
)

print(
    "edgetpu_list_devices:",
    hasattr(dll, "edgetpu_list_devices")
)

# ==========================================================
# Jangan memanggil create_delegate sembarangan dulu.
# ==========================================================

print("\nTEST SELESAI")
print("=" * 60)