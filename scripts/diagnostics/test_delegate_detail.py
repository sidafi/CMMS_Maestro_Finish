import ctypes

DLL = r"C:\Windows\System32\edgetpu.dll"

print("=" * 70)
print("DIRECT TFLITE EDGE TPU DELEGATE TEST")
print("=" * 70)

# Sama seperti tflite_runtime:
lib = ctypes.pydll.LoadLibrary(DLL)

print("DLL loaded successfully")
print("Handle:", lib._handle)

# ----------------------------------------------------------
# Signature persis seperti tflite_runtime Delegate()
# ----------------------------------------------------------

REPORT_ERROR = ctypes.CFUNCTYPE(None, ctypes.c_char_p)

lib.tflite_plugin_create_delegate.argtypes = [
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.c_int,
    REPORT_ERROR
]

lib.tflite_plugin_create_delegate.restype = ctypes.c_void_p

lib.tflite_plugin_destroy_delegate.argtypes = [
    ctypes.c_void_p
]

lib.tflite_plugin_destroy_delegate.restype = None

# ----------------------------------------------------------
# Error callback
# ----------------------------------------------------------

errors = []

def report_error(message):
    if message:
        text = message.decode("utf-8", errors="replace")
        errors.append(text)
        print("[EDGETPU ERROR]")
        print(text)

callback = REPORT_ERROR(report_error)

# ----------------------------------------------------------
# Tidak menggunakan options
# ----------------------------------------------------------

options_keys = (ctypes.c_char_p * 0)()
options_values = (ctypes.c_char_p * 0)()

print()
print("Memanggil tflite_plugin_create_delegate()...")
print()

delegate = lib.tflite_plugin_create_delegate(
    options_keys,
    options_values,
    0,
    callback
)

print()
print("=" * 70)

if delegate:
    print("!!! DELEGATE BERHASIL DIBUAT !!!")
    print("Delegate pointer:", hex(delegate))

    lib.tflite_plugin_destroy_delegate(delegate)

    print("Delegate berhasil dihancurkan.")

else:
    print("!!! DELEGATE GAGAL DIBUAT !!!")
    print("Delegate pointer: NULL")

    if errors:
        print()
        print("ERROR MESSAGE DARI EDGETPU:")
        for error in errors:
            print(">", error)
    else:
        print()
        print("Tidak ada error message dari Edge TPU.")

print("=" * 70)