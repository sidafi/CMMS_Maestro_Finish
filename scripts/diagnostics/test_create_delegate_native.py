import ctypes

DLL = r"C:\Windows\System32\edgetpu.dll"

print("=" * 70)
print("NATIVE EDGETPU CREATE DELEGATE")
print("=" * 70)

dll = ctypes.WinDLL(DLL)

# ----------------------------------------------------------
# Types
# ----------------------------------------------------------

REPORT_ERROR = ctypes.CFUNCTYPE(None, ctypes.c_char_p)

# ----------------------------------------------------------
# Error callback
# ----------------------------------------------------------

errors = []

def report_error(msg):
    if msg:
        text = msg.decode("utf-8", errors="replace")
        errors.append(text)
        print("[EDGE TPU ERROR]")
        print(text)

callback = REPORT_ERROR(report_error)

# ----------------------------------------------------------
# edgetpu_create_delegate
#
# DeviceType
# device path
# options keys
# options values
# number options
# error callback
# ----------------------------------------------------------

dll.edgetpu_create_delegate.argtypes = [
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.c_size_t,
    REPORT_ERROR
]

dll.edgetpu_create_delegate.restype = ctypes.c_void_p

# ----------------------------------------------------------
# No options
# ----------------------------------------------------------

keys = (ctypes.c_char_p * 0)()
values = (ctypes.c_char_p * 0)()

device_type = 1
device_path = b"/sys/bus/usb/devices/2-5"

print("Device type :", device_type)
print("Device path :", device_path.decode())

print()
print("Memanggil edgetpu_create_delegate()...")
print()

delegate = dll.edgetpu_create_delegate(
    device_type,
    device_path,
    keys,
    values,
    0,
    callback
)

print()
print("=" * 70)

if delegate:
    print("!!! DELEGATE BERHASIL DIBUAT !!!")
    print("Pointer:", hex(delegate))

    dll.edgetpu_free_delegate.argtypes = [ctypes.c_void_p]
    dll.edgetpu_free_delegate(delegate)

    print("Delegate berhasil dibebaskan.")

else:
    print("!!! DELEGATE GAGAL DIBUAT !!!")
    print("Pointer: NULL")

    if errors:
        print()
        print("Pesan error:")
        for error in errors:
            print(">", error)
    else:
        print()
        print("Tidak ada pesan error dari runtime.")

print("=" * 70)