import ctypes

DLL = r"C:\Windows\System32\edgetpu.dll"

print("=" * 60)
print("TEST NATIVE EDGETPU DLL")
print("=" * 60)

dll = ctypes.WinDLL(DLL)

print("DLL berhasil dimuat")
print("Handle:", dll._handle)

# ----------------------------------------------------------
# edgetpu_version
# ----------------------------------------------------------
dll.edgetpu_version.restype = ctypes.c_char_p

version = dll.edgetpu_version()

print("\nEdge TPU Version:")
print(version.decode("utf-8", errors="replace") if version else "NULL")

# ----------------------------------------------------------
# edgetpu_list_devices
# ----------------------------------------------------------
dll.edgetpu_list_devices.restype = ctypes.c_void_p

devices = dll.edgetpu_list_devices()

print("\nDevice list pointer:")
print(devices)

print("=" * 60)