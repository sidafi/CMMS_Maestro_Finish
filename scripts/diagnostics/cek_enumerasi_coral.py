import ctypes

DLL = r"C:\Windows\System32\edgetpu.dll"

print("=" * 70)
print("EDGE TPU DEVICE ENUMERATION")
print("=" * 70)

dll = ctypes.WinDLL(DLL)

# ----------------------------------------------------------
# Struktur berdasarkan API Edge TPU C
# ----------------------------------------------------------

class EdgeTpuDevice(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("path", ctypes.c_char_p),
    ]

# ----------------------------------------------------------
# edgetpu_list_devices(size_t* num_devices)
# ----------------------------------------------------------

dll.edgetpu_list_devices.argtypes = [
    ctypes.POINTER(ctypes.c_size_t)
]

dll.edgetpu_list_devices.restype = ctypes.POINTER(EdgeTpuDevice)

# ----------------------------------------------------------
# edgetpu_free_devices()
# ----------------------------------------------------------

dll.edgetpu_free_devices.argtypes = [
    ctypes.POINTER(EdgeTpuDevice)
]

dll.edgetpu_free_devices.restype = None

# ----------------------------------------------------------
# Enumerate
# ----------------------------------------------------------

num_devices = ctypes.c_size_t(0)

print("Memanggil edgetpu_list_devices()...")

devices = dll.edgetpu_list_devices(
    ctypes.byref(num_devices)
)

print()
print("Jumlah device:", num_devices.value)
print("Pointer:", devices)

# ----------------------------------------------------------
# Tampilkan device
# ----------------------------------------------------------

if devices and num_devices.value > 0:

    for i in range(num_devices.value):

        dev = devices[i]

        print()
        print("Device", i)
        print("  Type :", dev.type)

        if dev.path:
            print(
                "  Path :",
                dev.path.decode("utf-8", errors="replace")
            )
        else:
            print("  Path : NULL")

    dll.edgetpu_free_devices(devices)

else:

    print()
    print("TIDAK ADA EDGE TPU YANG BERHASIL DIENUMERASI.")

print()
print("=" * 70)