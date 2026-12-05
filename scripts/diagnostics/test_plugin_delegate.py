import ctypes

DLL = r"C:\Windows\System32\edgetpu.dll"

print("=" * 60)
print("TEST TFLITE PLUGIN EDGETPU")
print("=" * 60)

dll = ctypes.WinDLL(DLL)

print("DLL loaded:", hex(dll._handle))

# ==========================================================
# Cek export
# ==========================================================

create = dll.tflite_plugin_create_delegate
destroy = dll.tflite_plugin_destroy_delegate

print("create delegate :", hex(ctypes.cast(create, ctypes.c_void_p).value))
print("destroy delegate:", hex(ctypes.cast(destroy, ctypes.c_void_p).value))

# ==========================================================
# Jangan panggil fungsi dulu.
# Kita hanya memastikan API tersedia.
# ==========================================================

print()
print("TFLite plugin API tersedia.")
print("=" * 60)